"""Run one online 60-cube JefiPIC FREE arm and reuse the sealed plate baselines."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import subprocess
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from reuse_online import load_inputs


HERE = Path(__file__).resolve().parent
V036 = HERE.parents[1]
ROOT = V036 / 'V036_P54_25K_ONLINE_PILOT/p55et_plate_g4/fine_free_60'
CASE_ID = 'P55DK_PEC_PLATE_BIMODAL_TOPHAT_V1:D072'
RESULT = 'P55FE_PLATE_FINE_FREE_RESULTS.zip'
OBS = 'FINE_FREE_OBSERVABLES.npz'
AUDIT = 'FINE_FREE_AUDIT.json'
COMPLETE = 'COMPLETE.json'
STEPS = 778
FINE_TICKS = 4*STEPS
CELLS = 60
H_M = .00125/3.
COUNTS = (28112, 14056)
HISTORY_BYTES = (4*(STEPS+2)+8)*(4*CELLS**3 + 3*(CELLS+1)*CELLS**2)*8


class ResourceStop(RuntimeError):
    pass


class EvidenceConflict(RuntimeError):
    pass


def digest(path):
    hashed = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            hashed.update(block)
    return hashed.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def dump(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def verify_delivery():
    manifest = HERE / 'MANIFEST.json'
    for name, entry in read(manifest)['files'].items():
        path = (HERE / name).resolve()
        if (HERE not in path.parents or not path.is_file() or path.stat().st_size != entry['bytes']
                or digest(path) != entry['sha256']):
            raise EvidenceConflict(f'P55FE delivery differs at {name}')
    return digest(manifest)


def gpu_choice():
    value = os.environ.get('GPU_ID', '')
    if not re.fullmatch(r'[0-9]+', value):
        raise ResourceStop('Set GPU_ID to the physical device index before starting the 60-cube run')
    index = int(value)
    names = ('index', 'name', 'uuid', 'pci.bus_id', 'memory.free', 'memory.total', 'driver_version')
    command = ['nvidia-smi', f'--id={index}', '--query-gpu='+','.join(names), '--format=csv,noheader,nounits']
    try:
        raw = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=15)
        row, = csv.reader(io.StringIO(raw), skipinitialspace=True)
        meta = {key: field.strip() for key, field in zip(names, row)}
        if (len(row) != len(names) or meta['index'] != str(index)
                or not re.fullmatch(r'GPU-[0-9a-fA-F-]+', meta['uuid'])):
            raise ValueError('The reported CUDA UUID or device index does not match')
        meta['free_bytes_before_CUDA'] = int(meta['memory.free'])*(1 << 20)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ResourceStop(f'GPU_ID={index}: {exc}') from exc
    return meta


@contextmanager
def lease(experiment):
    lock = experiment / 'ACTIVE.lock'
    try:
        handle = lock.open('x', encoding='ascii')
    except FileExistsError as exc:
        raise EvidenceConflict(f'An active or interrupted worker owns {lock}') from exc
    try:
        with handle:
            handle.write(f'{os.getpid()}\n')
        yield
    finally:
        lock.unlink()


def verify_online(folder, data):
    audit = read(folder / AUDIT)
    guard = audit['continuity']
    if (audit['status'] != 'P55FE_FINE_FREE_COMPLETE' or audit['case_id'] != CASE_ID
            or audit['branch'] != 'FREE' or audit['particle_pushes'] != STEPS
            or audit['source_shape'] != [CELLS]*3 or audit['gather_shape'] != [CELLS]*3
            or abs(audit['source_spacing_m']-H_M) > 1e-18 or abs(audit['gather_spacing_m']-H_M) > 1e-18
            or audit['history_payload_bytes'] != HISTORY_BYTES or audit['deposition_time_factor'] != 4
            or any(audit[name] != 0 for name in ('local_FDTD_steps', 'surface_frames',
                                                  'nonzero_feedback_boris_steps', 'new_large_step_files'))
            or audit['future_history_exact_zero'] is not True
            or audit['exact_rho_self_zero_and_six_adjacent_face_offsets_every_live_query'] is not True
            or audit['initialization_sha256'] != data['cfg']['particle_sha256']
            or audit['observations_sha256'] != digest(folder / OBS)
            or audit['history_last_committed_tick'] != FINE_TICKS or guard['samples'] != FINE_TICKS
            or guard['exact_CIC_face_continuity_pass'] is not True
            or guard['rho_history_roundoff_consistency_pass'] is not True
            or not 0 <= guard['worst_mixed_gate_ratio'] <= 1.):
        raise EvidenceConflict('New online 60-cube source, push count or V032 gates differ')
    names = dict(field_t_s=(STEPS+1,), point_m=(1,3), fields_SI=(STEPS+1,1,6),
                 near_t_s=(STEPS,), near_point_m=(3,3), near_fields_SI=(STEPS,3,6),
                 momentum_t_s=(STEPS,), momentum_kg_m_s=(STEPS,2,3), counts=(STEPS+1,2),
                 live_CIC_nodes=(STEPS,), lobe_momentum_kg_m_s=(STEPS,2,2,3),
                 lobe_dipole_C_m=(STEPS+1,2,3), lobe_particle_counts_per_species=(2,))
    cfg = data['cfg']
    dt = cfg['dt_s']
    with np.load(folder / OBS, allow_pickle=False) as fields:
        for name, shape in names.items():
            arr = fields[name]
            if arr.shape != shape or not np.isfinite(arr).all():
                raise EvidenceConflict(f'New online observable is incomplete or nonfinite: {name}')
        for name, expected in (
                ('point_m', cfg['probes_m']), ('near_point_m', data['near']),
                ('field_t_s', np.arange(STEPS+1)*dt), ('near_t_s', np.arange(STEPS)*dt),
                ('momentum_t_s', (np.arange(STEPS)+.5)*dt),
                ('counts', np.full((STEPS+1,2),sum(COUNTS))), ('lobe_particle_counts_per_species', COUNTS)):
            if not np.array_equal(fields[name], expected):
                raise EvidenceConflict(f'New online clock, probe or particle count differs: {name}')
        nodes = fields['live_CIC_nodes']
        if (not np.all((nodes > 0) & (nodes <= CELLS**3))
                or audit['verified_CIC_gather_center_requests'] != int(nodes.sum())
                or any(np.any(fields[key]) for key in ('scattered_SI', 'near_scattered_SI', 'max_scatter_push_norm'))):
            raise EvidenceConflict('Invalid online CIC coverage or nonzero PEC field in FREE')
        lobe_mom = fields['lobe_momentum_kg_m_s']
        total_mom = fields['momentum_kg_m_s']
        err = np.max(np.abs(lobe_mom.sum(axis=1)-total_mom))
        roundoff = 1024*np.finfo(np.float64).eps*np.max(np.abs(lobe_mom).sum(axis=1))
        if err > roundoff or np.any(fields['lobe_dipole_C_m'][0] != 0.):
            raise EvidenceConflict('Lobe sums or initial paired charge check disagrees with online state')
    return audit


def one_arm(experiment, data, identity, scope):
    receipt = experiment / COMPLETE
    if receipt.exists():
        seal = read(receipt)
        if seal['identity'] != identity or set(seal['hashes']) != {OBS, AUDIT}:
            raise EvidenceConflict('Stored new online experiment identity differs')
        directory = (experiment / seal['attempt']).resolve()
        if (directory.parent != experiment.resolve() or not directory.is_dir()
                or any(digest(directory/name) != bound for name, bound in seal['hashes'].items())):
            raise EvidenceConflict('Stored new online experiment payload differs')
        return directory, verify_online(directory, data), True
    gpu = gpu_choice()
    scope['GPU'] = gpu
    if gpu['free_bytes_before_CUDA'] < HISTORY_BYTES:
        raise ResourceStop(f'FP64 online history alone needs {HISTORY_BYTES/2**30:.2f} GiB of free memory')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    from fine_free_worker import run_fine_free

    directory = experiment / ('attempt_' + stamp())
    directory.mkdir()
    dump(directory / 'JOB.json', dict(identity=identity, GPU=gpu))
    scope['online_60_FREE'] = 'STARTED'
    print(f'P55FE START 60³ JefiPIC online FREE on GPU{gpu["index"]} {gpu["uuid"]}', flush=True)
    try:
        run_fine_free(V036, directory, data['cfg'], data['initial'], data['near'], data['lobe_ids'], gpu['uuid'])
    except MemoryError as exc:
        raise ResourceStop(str(exc)) from exc
    audit = verify_online(directory, data)
    dump(receipt, dict(identity=identity, attempt=directory.name,
                       hashes={name: digest(directory / name) for name in (OBS, AUDIT)}))
    return directory, audit, False


def pack(out):
    paths = sorted(p for p in out.iterdir() if p.is_file() and p.suffix in ('.json','.npz','.log','.csv'))
    catalog = out / 'RESULT_CATALOG.json'
    dump(catalog, {path.name: digest(path) for path in paths})
    target = out / RESULT
    pending = target.with_suffix('.zip.partial')
    with ZipFile(pending, 'x', ZIP_DEFLATED) as zipped:
        for path in (*paths, catalog):
            zipped.write(path, path.name)
    pending.replace(target)
    return target


def controller(run):
    out = ROOT / ('report_' + stamp())
    out.mkdir(parents=True)
    scope = dict(case_id=CASE_ID, run_requested=run, online_60_FREE='NOT_STARTED',
                 planned_60_FREE_Boris_steps=STEPS, completed_60_FREE_Boris_steps=None,
                 new_WarpX_steps=0, new_20cube_steps=0, new_40cube_steps=0, new_PEC_steps=0,
                 new_large_per_step_files=0, planned_history_bytes=HISTORY_BYTES)
    code, status = 2, 'P55FE_INPUT_OR_EXECUTION_FAILURE'
    try:
        from fine_free_worker import verified_helper_paths

        release = verify_delivery()
        data = load_inputs(V036, HERE)
        helpers = {str(path): hashed for _, path, hashed in verified_helper_paths(V036)}
        identity = dict(case_id=CASE_ID, P55FE_manifest_sha256=release, parents=data['identity'],
                        additional_worker_source_sha256=helpers, source_shape=[CELLS]*3, source_spacing_m=H_M,
                        source_history_slots=4*(STEPS+2)+8)
        dump(out / 'INPUT_REUSE.json', data['provenance'])
        dump(out / 'PLAN.json', identity)
        print('P55FE_INPUTS_VERIFIED', flush=True)
        if run:
            key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
            experiment = ROOT / ('experiment_' + key)
            experiment.mkdir(exist_ok=True)
            with lease(experiment):
                folder, audit, reused = one_arm(experiment, data, identity, scope)
                dump(out / AUDIT, audit)
                scope['online_60_FREE'] = 'VERIFIED_REUSE' if reused else 'MEASURED'
                scope['completed_60_FREE_Boris_steps'] = STEPS
                scope['new_60_FREE_Boris_steps'] = 0 if reused else STEPS
                from compare_online_free import compare_online_free
                compare_online_free(data, folder / OBS, out)
                status, code = 'P55FE_ONLINE_FREE_COMPARED', 0
        else:
            status, code = 'P55FE_INPUTS_VERIFIED_ONLY', 0
    except ResourceStop as exc:
        scope['error'] = str(exc)
        status, code = 'P55FE_RESOURCE_BLOCKED', 4
    except EvidenceConflict as exc:
        scope['error'] = str(exc)
        status, code = 'P55FE_EVIDENCE_CONFLICT', 5
    except KeyboardInterrupt:
        status, code = 'P55FE_INTERRUPTED', 130
    except Exception as exc:
        scope['error'] = str(exc)
        (out / 'ERROR.log').write_text(traceback.format_exc(), encoding='utf-8')
        traceback.print_exc()
    dump(out / 'RUN_SCOPE.json', dict(scope, status=status, execution_exit_code=code))
    if 'error' in scope:
        print(scope['error'], flush=True)
    print(f'{status}\nPYTHON_EXIT_CODE: {code}\nRESULT_ZIP: {pack(out)}', flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Verify the frozen inputs on CPU')
    mode.add_argument('--run', action='store_true', help='Measure a new FREE arm or read the sealed result')
    return controller(parser.parse_args().run)


if __name__ == '__main__':
    raise SystemExit(main())
