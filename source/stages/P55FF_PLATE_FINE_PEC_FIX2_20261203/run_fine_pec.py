"""Run one thin-plate 60-cube JefiPIC PEC arm and reuse the sealed FREE and WarpX."""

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

from reuse_pec import load_inputs


HERE = Path(__file__).resolve().parent
V036 = HERE.parents[1]
ROOT = V036 / 'V036_P54_25K_ONLINE_PILOT/p55et_plate_g4/fine_pec_60'
CASE_ID = 'P55DK_PEC_PLATE_BIMODAL_TOPHAT_V1:D072'
RESULT = 'P55FF_PLATE_FINE_PEC_RESULTS.zip'
OBS = 'FINE_PEC_OBSERVABLES.npz'
AUDIT = 'FINE_PEC_AUDIT.json'
STEPS = 778
FINE_TICKS = 4*STEPS
N = 60
H = .00125/3.
PARTICLES = 42168
SURFACE_POINTS = 6146
VOLUME_BYTES = (FINE_TICKS+16)*(4*N**3+3*(N+1)*N**2)*8
SHELL_BYTES = (FINE_TICKS+16)*4*SURFACE_POINTS*8


class ResourceStop(RuntimeError):
    pass


class EvidenceConflict(RuntimeError):
    pass


def digest(path):
    checksum = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def verify_delivery():
    path = HERE/'MANIFEST.json'
    for name, item in read(path)['files'].items():
        target = (HERE/name).resolve()
        if (HERE not in target.parents or not target.is_file()
                or target.stat().st_size != item['bytes'] or digest(target) != item['sha256']):
            raise EvidenceConflict(f'P55FF delivery differs at {target}')
    return digest(path)


def gpu_choice():
    value = os.environ.get('GPU_ID', '')
    if not re.fullmatch(r'[0-9]+', value):
        raise ResourceStop('Set GPU_ID to the physical device index for the new PEC run')
    index = int(value)
    names = ('index','name','uuid','pci.bus_id','memory.free','memory.total','driver_version')
    args = ['nvidia-smi',f'--id={index}','--query-gpu='+','.join(names),'--format=csv,noheader,nounits']
    try:
        raw = subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=15)
        fields, = csv.reader(io.StringIO(raw), skipinitialspace=True)
        result = dict(zip(names, (field.strip() for field in fields)))
        if (len(fields) != len(names) or result['index'] != str(index)
                or not re.fullmatch(r'GPU-[0-9a-fA-F-]+', result['uuid'])):
            raise ValueError('Unexpected physical index or UUID in nvidia-smi')
        result['free_bytes_before_CUDA'] = int(result['memory.free'])*(1 << 20)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise ResourceStop(f'GPU_ID={index}: {exc}') from exc
    return result


@contextmanager
def lease(experiment):
    lock = experiment/'ACTIVE.lock'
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


def pack(out):
    paths = sorted(p for p in out.iterdir() if p.is_file() and p.suffix in ('.json','.npz','.csv','.log'))
    catalog = out/'RESULT_CATALOG.json'
    dump(catalog, {p.name: digest(p) for p in paths})
    target = out/RESULT
    temp = target.with_suffix('.zip.partial')
    with ZipFile(temp, 'x', ZIP_DEFLATED) as z:
        for path in (*paths, catalog):
            z.write(path, path.name)
    temp.replace(target)
    return target


def verify_observations(folder, data, audit):
    cfg = data['cfg']
    dt = cfg['dt_s']
    fit = dict(fields_SI=(STEPS+1,1,6), incident_SI=(STEPS+1,1,6), scattered_SI=(STEPS+1,1,6),
               near_fields_SI=(STEPS,3,6), near_incident_SI=(STEPS,3,6), near_scattered_SI=(STEPS,3,6),
               momentum_kg_m_s=(STEPS,2,3), live_CIC_nodes=(STEPS,), max_scatter_push_norm=(STEPS,),
               surface_net_charge_C=(STEPS,6), surface_centered_pz_C_m=(STEPS,2),
               surface_integral_Kz_A_m=(STEPS,), surface_transfer_gate_ratio=(STEPS,), mapper_defects=(STEPS,3))
    with np.load(folder/OBS, allow_pickle=False) as bank:
        for name, shape in fit.items():
            arr = bank[name]
            if arr.shape != shape or not np.isfinite(arr).all():
                raise EvidenceConflict(f'Incomplete or nonfinite new PEC observable {name}')
        for name, expected in {
                'counts': np.full((STEPS+1,2), PARTICLES),
                'field_t_s': np.arange(STEPS+1)*dt,
                'near_t_s': np.arange(STEPS)*dt,
                'momentum_t_s': (np.arange(STEPS)+.5)*dt,
                'point_m': cfg['probes_m'],
                'near_point_m': data['near'],
                }.items():
            if not np.array_equal(expected, bank[name]):
                raise EvidenceConflict(f'Completed PEC case, times, probes or population changed at {name}')
        for prefix in ('', 'near_'):
            incident, scattered, total = (bank[prefix+name] for name in ('incident_SI','scattered_SI','fields_SI'))
            tolerance = 16*np.finfo(np.float64).eps*(np.abs(incident)+np.abs(scattered))
            if np.any(np.abs((incident+scattered)-total) > tolerance):
                raise EvidenceConflict(f'Incident/scattered closure failed for {prefix}fields')
        live = bank['live_CIC_nodes']
        peak = bank['max_scatter_push_norm']
        onset = np.flatnonzero(peak>0.)
        defects = bank['mapper_defects']
        if (not np.all((live>0)&(live<=N**3)) or np.any(peak<0.)
                or not len(onset) or onset[0] <= 0
                or audit['first_nonzero_feedback_step_zero_based'] != int(onset[0])
                or audit['nonzero_feedback_boris_steps'] != len(onset)
                or not np.any(bank['scattered_SI'] != 0.)
                or not np.any(bank['near_scattered_SI'] != 0.)):
            raise EvidenceConflict('Live CIC support or causal nonzero feedback receipt differs')
        if not np.all((defects >= 0.) & (defects <= 64*np.finfo(np.float64).eps)):
            raise EvidenceConflict('Surface mapper per-frame audit exceeded the original tolerance')


def verify_online(folder, data):
    audit = read(folder/AUDIT)
    ct, flux, tf4 = (audit[k] for k in ('continuity','flux','TF4'))
    half_k = audit['half_K']
    original = data['reference']['G4_PEC']['receipt']['method']
    expected_geometry = original['local_geometry']
    if (audit['case_id'] != CASE_ID or audit['branch'] != 'PEC'
            or audit['status'] != 'P55FF_FINE_PEC_COMPLETE'
            or audit['observations_sha256'] != digest(folder/OBS)
            or audit['source_shape'] != [N]*3 or audit['gather_shape'] != [N]*3
            or abs(audit['source_spacing_m']-H) > 1e-18
            or audit['particle_pushes'] != STEPS or audit['history_last_committed_tick'] != FINE_TICKS
            or not ct['exact_CIC_face_continuity_pass'] or not ct['rho_history_roundoff_consistency_pass']
            or ct['samples'] != FINE_TICKS or not 0. <= ct['worst_mixed_gate_ratio'] <= 1.
            or audit['local_updates'] != 2*STEPS+1 or audit['surface_frames'] != STEPS
            or flux['frames_checked'] != STEPS or not flux['pass_flux_gates']
            or half_k['even_half_steps'] != STEPS or half_k['odd_half_steps'] != STEPS
            or half_k['fallback_half_steps'] != 0
            or tf4['published_finalized_frames'] != STEPS or tf4['last_finalized_fine_tick'] != FINE_TICKS-4
            or tf4['compact_source_points'] != SURFACE_POINTS
            or tf4['compact_history_bytes'] != SHELL_BYTES
            or not tf4['all_published_rows_verified_zero_interior']
            or any(tf4[k] != original['TF4'][k] for k in
                   ('source_index_sha256','mapper_plan_sha256','mapped_rows','source_shape'))
            or any(audit['local_geometry'].get(k) != expected_geometry[k] for k in
                   ('spacing','local_shape','surface_indices','physical_bounds','pml_cells','guard_cells'))
            or audit['max_boundary_residual'] != 0.):
        raise EvidenceConflict('New PEC branch did not meet the frozen source, Yee or surface gates')
    verify_observations(folder, data, audit)
    return audit


def one_arm(experiment, data, identity, scope, report):
    seal = experiment/'COMPLETE.json'
    if seal.exists():
        saved = read(seal)
        folder = (experiment/saved['attempt']).resolve()
        if (saved['identity'] != identity or folder.parent != experiment.resolve()
                or set(saved['sha256']) != {OBS,AUDIT}
                or any(digest(folder/name) != expected for name,expected in saved['sha256'].items())):
            raise EvidenceConflict('The sealed new PEC result or its identity differs')
        return folder, verify_online(folder,data), True
    gpu = gpu_choice()
    scope['GPU'] = gpu
    dump(report/'PREFLIGHT.json', dict(GPU=gpu, volume_history_bytes=VOLUME_BYTES,
                                       compact_surface_history_bytes=SHELL_BYTES))
    if gpu['free_bytes_before_CUDA'] < VOLUME_BYTES+SHELL_BYTES:
        raise ResourceStop(f'Source histories alone need {(VOLUME_BYTES+SHELL_BYTES)/2**30:.2f} GiB free')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    os.environ['NUMBA_CUDA_PER_THREAD_DEFAULT_STREAM'] = '0'
    os.environ['CUDA_PYTHON_CUDA_PER_THREAD_DEFAULT_STREAM'] = '0'
    from fine_pec_worker import run_fine_pec

    folder = experiment/('attempt_'+stamp())
    folder.mkdir()
    scope['online_60_PEC'] = 'STARTED'
    dump(folder/'JOB.json', dict(identity=identity, GPU=gpu))
    print(f'P55FF START 60³ JefiPIC online PEC on GPU{gpu["index"]} {gpu["uuid"]}',flush=True)
    try:
        run_fine_pec(V036,folder,data['cfg'],data['initial'],data['near'],data['lobe_ids'],gpu['uuid'])
    except MemoryError as exc:
        raise ResourceStop(str(exc)) from exc
    audit = verify_online(folder, data)
    dump(seal, dict(identity=identity, attempt=folder.name,
                    sha256={key:digest(folder/key) for key in (OBS,AUDIT)}))
    return folder, audit, False


def controller(run):
    out = ROOT/('report_'+stamp())
    out.mkdir(parents=True)
    scope = dict(case_id=CASE_ID, run_requested=run, online_60_PEC='NOT_STARTED',
                 planned_60_PEC_Boris_steps=STEPS, completed_60_PEC_Boris_steps=None,
                 new_60_FREE_steps=0, new_WarpX_steps=0, new_20cube_steps=0, new_40cube_steps=0,
                 new_large_per_step_files=0)
    status, code = 'P55FF_INPUT_OR_EXECUTION_FAILURE', 2
    try:
        from fine_pec_worker import verify_pec_sources

        release = verify_delivery()
        data = load_inputs(V036,HERE)
        local_sources = verify_pec_sources(V036,data['fe_dir'])
        identity = dict(case_id=CASE_ID, P55FF_manifest_sha256=release, parents=data['identity'],
                        frozen_local_sources=local_sources, source_shape=[N]*3, source_spacing_m=H,
                        local_grid_scope='P55ET frozen plate PEC geometry/Yee/CPML/guard')
        dump(out/'PLAN.json',identity)
        dump(out/'INPUT_REUSE.json',data['provenance'])
        print('P55FF_INPUTS_VERIFIED',flush=True)
        if run:
            key = sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
            experiment = ROOT/('experiment_'+key)
            experiment.mkdir(exist_ok=True)
            with lease(experiment):
                folder,audit,reused = one_arm(experiment,data,identity,scope,out)
                dump(out/AUDIT,audit)
                scope['online_60_PEC'] = 'VERIFIED_REUSE' if reused else 'MEASURED'
                scope['completed_60_PEC_Boris_steps'] = STEPS
                scope['new_60_PEC_Boris_steps'] = 0 if reused else STEPS
                from compare_online_pec import compare_online_pec

                comparison = compare_online_pec(data,folder/OBS,audit,out)
                scope['original_164_PEC_total_E_and_Ez_below_5_percent'] = comparison[
                    'fine_far_PEC_total_electric_gate_pass']
                status,code = 'P55FF_ONLINE_PEC_COMPARED',0
        else:
            status,code = 'P55FF_INPUTS_VERIFIED_ONLY',0
    except ResourceStop as exc:
        scope['error'] = str(exc)
        status,code = 'P55FF_RESOURCE_BLOCKED',4
    except EvidenceConflict as exc:
        scope['error'] = str(exc)
        status,code = 'P55FF_EVIDENCE_CONFLICT',5
    except KeyboardInterrupt:
        status,code = 'P55FF_INTERRUPTED',130
    except Exception as exc:
        scope['error'] = str(exc)
        (out/'ERROR.log').write_text(traceback.format_exc(),encoding='utf-8')
        traceback.print_exc()
    dump(out/'RUN_SCOPE.json',dict(scope,status=status,execution_exit_code=code))
    if 'error' in scope:
        print(scope['error'],flush=True)
    print(f'{status}\nPYTHON_EXIT_CODE: {code}\nRESULT_ZIP: {pack(out)}',flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true',help='Verify the inputs on CPU')
    mode.add_argument('--run',action='store_true',help='Measure one PEC arm or reuse its sealed output')
    return controller(parser.parse_args().run)


if __name__ == '__main__':
    raise SystemExit(main())
