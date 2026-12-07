"""Run one cached D072 pair with online parity checks and a sealed EC reference."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, perf_counter, time_ns
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
NAMES = {
    'EC': 'P55EC_D072_ONLINE_G4_20261129',
    'EG': 'P55EG_D072_G4_CACHE_20261130',
    'EF': 'P55EF_D072_INCIDENT_STAGE_20261130',
    'BW': 'P55BW_P55BO_ONLINE_YEE_20261122',
}
PARENTS = {key: HERE.with_name(name) for key, name in NAMES.items()}
BASE = Path(os.environ.get("JEFIPIC_DATA_GENERATION", "data_generation")).expanduser().resolve()
V036 = BASE/'V036_farfield_distance_observation_scaling_V2'
OUTPUT = V036/'V036_P54_25K_ONLINE_PILOT'/'p55eh_d072_online_cache'
ARCHIVE = 'P55EH_D072_ONLINE_CACHE_RESULTS.zip'
OBS = 'OBSERVABLES.npz'
GATE = 'PREFIX_PARITY.json'
BRANCHES = ('PEC', 'FREE')
STARTUP_GIB = 32.
RESERVE_GIB = 8.


class EvidenceError(RuntimeError):
    """A supplied or retained archive did not match its sealed identity."""


class ResourceBlocked(RuntimeError):
    """The selected GPU, host or disk has insufficient available resources."""


class NumericalGateError(RuntimeError):
    """A conditional prefix or numerical guard failed."""


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Invalid JSON value {type(value).__name__}')


def dump(path, contents):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(contents, indent=2, ensure_ascii=False, allow_nan=False, default=encode)+'\n',
                   encoding='utf-8')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise EvidenceError(f'Missing or changed SHA256: {path}')


def verify_package(folder, expected=None):
    manifest = folder/'MANIFEST.json'
    if not manifest.is_file():
        raise EvidenceError(f'Missing installed package manifest: {manifest}')
    digest = sha(manifest)
    if expected is not None and digest != expected:
        raise EvidenceError(f'Unexpected package manifest: {manifest}')
    for name, entry in read(manifest)['files'].items():
        path = (folder/name).resolve()
        if folder.resolve() not in path.parents:
            raise EvidenceError(f'Manifest path escapes {folder}: {name}')
        verify_file(path, entry['sha256'] if isinstance(entry, dict) else entry)
    return digest


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def prepare():
    delivery = verify_package(HERE)
    pins = read(HERE/'PARENTS.json')
    for name in ('EC', 'EG'):
        verify_package(PARENTS[name], pins[name+'_manifest_SHA256'])
    for name, module in (('EF', 'ef_activity.py'), ('BW', 'gpu_activity.py')):
        verify_file(PARENTS[name]/module, pins[module])

    # EC owns the original solver dependency order; EG supplies only the cache.
    for name in ('EC', 'EG', 'EF'):
        path = str(PARENTS[name])
        if path not in sys.path:
            sys.path.append(path)
    import run_d072 as ec
    from eh_compare import load_baseline

    if Path(ec.__file__).resolve().parent != PARENTS['EC']:
        raise EvidenceError(f'Unexpected EC driver imported: {ec.__file__}')
    cfg, initial, window, near, _, ec_identity = ec.prepare()
    baseline_raw, baseline_seals, provenance = load_baseline(HERE/'evidence', cfg, window, near)
    for branch in BRANCHES:
        if baseline_seals[branch]['identity'] != ec_identity:
            raise EvidenceError(f'P55EC {branch} archive and live case or frozen hashes differ')
    identity = dict(delivery_SHA256=delivery, P55EC=ec_identity, P55EH_parent_SHA256=pins,
                    coarse_steps=778, candidates_CIC=8000,
                    incident='P55EC_UNIFIED_G4_WITH_P55EG_SHARED_FACE_J_CACHE')
    return ec, cfg, initial, window, near, baseline_raw, baseline_seals, provenance, identity


def get_gpu(out, branch=None):
    from frozen_contract import gpu_info, host_gib

    index = os.environ.get('GPU_ID', '')
    if not index.isdecimal():
        raise ResourceBlocked('Set GPU_ID to the selected physical nvidia-smi index')
    try:
        gpu = gpu_info(index)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ResourceBlocked(f'Cannot query GPU {index}: {exc}') from exc
    host = host_gib()
    disk = shutil.disk_usage(out).free/2**30
    ready = gpu['free_GiB'] >= STARTUP_GIB and host >= 8. and disk >= 2.
    dump(out/('PREFLIGHT.json' if branch is None else f'PREFLIGHT_{branch}.json'),
         dict(status='P55EH_PREFLIGHT_READY' if ready else 'RESOURCE_BLOCKED', GPU=gpu,
              GPU_required_free_GiB=STARTUP_GIB, GPU_runtime_reserve_GiB=RESERVE_GIB,
              host_available_GiB=host, host_required_GiB=8., disk_free_GiB=disk, disk_required_GiB=2.))
    if not ready:
        raise ResourceBlocked(f'GPU free {gpu["free_GiB"]:.3f}/{STARTUP_GIB:.0f} GiB; '
                              f'host available {host:.3f}/8 GiB; disk free {disk:.3f}/2 GiB')
    print(f'P55EH_PREFLIGHT_READY {gpu["uuid"]} {gpu["free_GiB"]:.3f} GiB', flush=True)
    return gpu


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def worker(branch, out):
    job = read(out/'JOB.json')
    started = perf_counter()
    _, cfg, initial, _, near, _, _, _, identity = prepare()
    gpu = job['GPU']
    if (identity != job['identity'] or job['branch'] != branch
            or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu['uuid']):
        raise EvidenceError('Worker and controller disagree about the case or physical GPU')
    verified = perf_counter()
    runtime = BASE/'JefiPIC_Benchmark_A_Gate3_A0v004_refinedPEC_v008'/'v023_runtime'
    sys.path[:0] = [str(BASE/'JefiPIC-charge_conservation'), str(runtime), str(runtime/'vendor/local_fdtd')]
    from kit import Monitor, cu_context

    start_context = perf_counter()
    cp = cu_context(out, gpu, STARTUP_GIB)
    context_wall = perf_counter()-start_context
    from eh_online import run

    guard = Monitor(cp)

    def checkpoint(evidence):
        dump(out/GATE, evidence)
        print(f'P55EH {branch} {evidence["status"]}: {out/GATE}', flush=True)

    arrays, diagnostics = run(cfg, initial, near, branch, guard, checkpoint=checkpoint)
    cp.cuda.Stream.null.synchronize()
    if not (out/GATE).is_file() or read(out/GATE).get('passed') is not True:
        raise NumericalGateError(f'{branch} did not complete its same-history prefix check')
    start_output = perf_counter()
    tmp = out/'OBSERVABLES.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out/OBS)
    observables_sha = sha(out/OBS)
    dump(out/'COMPLETE.json', dict(status='D072_CACHED_ONLINE_BRANCH_COMPLETE', branch=branch,
                                  identity=identity, observations_sha256=observables_sha,
                                  prefix_SHA256=sha(out/GATE), GPU=gpu, GPU_monitor=guard.report(),
                                  input_verification_wall_s=verified-started,
                                  cuda_context_wall_s=context_wall,
                                  write_wall_s=perf_counter()-start_output,
                                  worker_wall_seconds=perf_counter()-started, **diagnostics))
    return 0


def monitor_worker(attempt, gpu, branch):
    from ef_activity import sampled_activity

    spec = importlib.util.spec_from_file_location('p55eh_pinned_gpu_activity', PARENTS['BW']/'gpu_activity.py')
    activity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(activity)
    monitor = activity.GPUActivity(gpu['uuid'])
    cmd = [sys.executable, '-B', '-u', str(HERE/'run_online_cache.py'), '--worker', branch, '--out', str(attempt)]
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu['uuid'], 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
    log = attempt/'WORKER.log'
    samples = []
    start = perf_counter()
    monitor.begin()
    try:
        with log.open('w', encoding='utf-8') as stream:
            first_us = time_ns()//1000
            proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            print(f'P55EH START {branch} pid {proc.pid} {gpu["uuid"]}\nWorker log: {log}', flush=True)
            next_report = monotonic()+30.
            try:
                while True:
                    samples.extend(monitor.poll())
                    try:
                        code = proc.wait(timeout=1.)
                        break
                    except subprocess.TimeoutExpired:
                        if monotonic() >= next_report:
                            with log.open('rb') as source:
                                source.seek(max(0, log.stat().st_size-4096))
                                lines = source.read().decode('utf-8', errors='replace').splitlines()
                            if lines:
                                print(lines[-1], flush=True)
                            next_report = monotonic()+30.
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                raise
            finally:
                last_us = time_ns()//1000
                process_wall = perf_counter()-start
                samples.extend(monitor.poll())
                telemetry = monitor.report()
                receipt = dict(GPU=gpu, worker_PID=proc.pid, telemetry=telemetry, samples=samples,
                               process_wall_s=process_wall, start_us=first_us, stop_us=last_us,
                               overall=sampled_activity(telemetry, samples, proc.pid, [(first_us, last_us)]))
                dump(attempt/'GPU_ACTIVITY.json', receipt)
    finally:
        monitor.close()
    if code:
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size-6144))
            print(stream.read().decode('utf-8', errors='replace'), flush=True)
    return code


def validate_evidence(folder, identity, branch):
    seal = read(folder/'COMPLETE.json')
    if (seal['status'] != 'D072_CACHED_ONLINE_BRANCH_COMPLETE' or seal['branch'] != branch
            or seal['identity'] != identity or not (folder/'GPU_ACTIVITY.json').is_file()):
        raise EvidenceError(f'Sealed branch identity or telemetry missing: {folder}')
    verify_file(folder/OBS, seal['observations_sha256'])
    verify_file(folder/GATE, seal['prefix_SHA256'])
    verify_file(folder/'GPU_ACTIVITY.json', seal['gpu_activity_SHA256'])
    activity = read(folder/'GPU_ACTIVITY.json')
    if (read(folder/GATE).get('passed') is not True
            or activity['GPU']['uuid'] != seal['GPU']['uuid']):
        raise EvidenceError(f'Sealed parity or physical GPU differed: {folder}')
    return read_npz(folder/OBS), seal


def timing_activity(seal, activity):
    from ef_activity import sampled_activity

    epochs = seal['timing_epochs']
    build = seal['cache_online']['build']
    spans = {
        'table_build': (build['start_us'], build['stop_us']),
        'prefix': (epochs['loop_start_ns']//1000, epochs['steady_start_ns']//1000),
        'steady': (epochs['steady_start_ns']//1000, epochs['loop_stop_ns']//1000),
    }
    return {name:sampled_activity(activity['telemetry'], activity['samples'], activity['worker_PID'], [span])
            for name,span in spans.items()}


def launch(run, report, identity, branch, scope, artifacts):
    final = run/branch
    if final.exists():
        artifacts[branch] = final
        scope['reused_cached_branches'].append(branch)
        print(f'P55EH REUSE {branch}: {final}', flush=True)
        return validate_evidence(final, identity, branch)

    gpu = get_gpu(report, branch)
    attempt = run/f'{branch}_attempt_{stamp()}'
    attempt.mkdir()
    artifacts[branch] = attempt
    dump(attempt/'JOB.json', dict(identity=identity, branch=branch, GPU=gpu))
    scope['launched_new_cached_branches'].append(branch)
    code = monitor_worker(attempt, gpu, branch)
    scope[f'{branch}_worker_exit'] = code
    if code == 4:
        raise ResourceBlocked(f'{branch} resource guard stopped. Read {attempt/"WORKER.log"}')
    if code == 3:
        raise NumericalGateError(f'{branch} numerical gate stopped. Read {attempt/"WORKER.log"}')
    if code == 5:
        raise EvidenceError(f'{branch} input evidence disagrees. Read {attempt/"WORKER.log"}')
    if code:
        raise RuntimeError(f'{branch} worker exit {code}. Read {attempt/"WORKER.log"}')

    seal = read(attempt/'COMPLETE.json')
    activity = read(attempt/'GPU_ACTIVITY.json')
    seal.update(gpu_activity_SHA256=sha(attempt/'GPU_ACTIVITY.json'),
                GPU_activity=activity['overall'], GPU_activity_by_phase=timing_activity(seal, activity),
                process_wall_s=activity['process_wall_s'])
    dump(attempt/'COMPLETE.json', seal)
    result = validate_evidence(attempt, identity, branch)
    attempt.rename(final)
    artifacts[branch] = final
    print(f'P55EH COMPLETE {branch}: {final}', flush=True)
    return result


def pack(out, artifacts):
    paths = {p.name:p for p in sorted(out.iterdir()) if p.is_file() and p.suffix in ('.json', '.log', '.npz')}
    for branch, folder in artifacts.items():
        for name in ('COMPLETE.json', 'GPU_ACTIVITY.json', 'GPU_RUNTIME.json', 'WORKER.log', GATE, OBS):
            path = folder/name
            if path.is_file():
                paths[f'{branch}/{name}'] = path
    dump(out/'RESULT_CATALOG.json', {name:sha(path) for name,path in paths.items()})
    paths['RESULT_CATALOG.json'] = out/'RESULT_CATALOG.json'
    tmp = out/(ARCHIVE+'.tmp')
    with ZipFile(tmp, 'w', ZIP_DEFLATED) as bundle:
        for name, path in paths.items():
            bundle.write(path, name)
    tmp.replace(out/ARCHIVE)
    print('RESULT_ZIP:', out/ARCHIVE, flush=True)


def status(exc):
    if isinstance(exc, (ResourceBlocked, MemoryError)) or type(exc).__name__ in ('ResourceBlocked', 'ResourceError', 'OutOfMemoryError'):
        return 4, 'RESOURCE_BLOCKED'
    if isinstance(exc, (EvidenceError, BlockingIOError)) or type(exc).__name__ == 'EvidenceError':
        return 5, 'EVIDENCE_CONFLICT_OR_ACTIVE'
    if isinstance(exc, NumericalGateError) or type(exc).__name__ == 'QualityError':
        return 3, 'NUMERICAL_GATE_STOPPED'
    return 2, 'INPUT_OR_EXECUTION_FAILURE'


def controller(run_requested):
    start = perf_counter()
    out = OUTPUT/f'report_{stamp()}'
    out.mkdir(parents=True)
    artifacts = {}
    code = 2
    scope = dict(status='INPUT_OR_EXECUTION_FAILURE', run_requested=run_requested,
                 launched_new_cached_branches=[], reused_cached_branches=[],
                 P55EC_baseline_reruns=0, WarpX_runs=0, dense_per_step_output_files=0,
                 original_P55C_source_gate='FAIL_P55C_RELATIVE_SOURCE_DIAGNOSTIC',
                 validation_scope='Cached online numerical equivalence to sealed P55EC D072')
    try:
        ec, cfg, _, window, near, refs, ref_seals, provenance, identity = prepare()
        dump(out/'IDENTITY.json', identity)
        dump(out/'BASELINE_PROVENANCE.json', provenance)
        if not run_requested:
            get_gpu(out)
            scope['status'], code = 'P55EH_PREFLIGHT_READY_ONLY', 0
        else:
            from eh_compare import make_report

            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
            run = OUTPUT/f'experiment_{key}'
            run.mkdir(exist_ok=True)
            with (run/'LOCK').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                data, seals = {}, {}
                for branch in BRANCHES:
                    data[branch], seals[branch] = launch(run, out, identity, branch, scope, artifacts)
                    ec.validate_reference(data[branch], cfg['particles_per_species'], 779, 778,
                                          np.asarray(cfg['probes_m']), cfg['dt_s'])
                    ec.validate_near(data[branch], near, cfg['dt_s'])
                    scope[f'{branch}_completed'] = True
                report, passed = make_report(cfg, window, near, refs, ref_seals, data, seals)
                dump(out/'D072_ONLINE_CACHE_REPORT.json', report)
                scope['status'] = 'P55EH_ONLINE_PAIR_MATCHED_P55EC' if passed else 'P55EH_ONLINE_PAIR_PARITY_UNMET'
                code = 0 if passed else 3
    except KeyboardInterrupt:
        scope.update(status='INTERRUPTED', error='Interrupted from terminal')
        code = 130
    except Exception as exc:
        code, label = status(exc)
        scope.update(status=label, error=repr(exc))
        traceback.print_exc()
    finally:
        dump(out/'RUN_SCOPE.json', dict(execution_exit_code=code, report_wall_before_pack_s=perf_counter()-start, **scope))
        pack(out, artifacts)
    print(f'{scope["status"]}\nPYTHON_EXIT_CODE: {code}', flush=True)
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--worker', choices=BRANCHES, help=argparse.SUPPRESS)
    parser.add_argument('--out', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is None:
        return controller(args.run)
    try:
        return worker(args.worker, args.out)
    except Exception as exc:
        traceback.print_exc()
        return status(exc)[0]


if __name__ == '__main__':
    raise SystemExit(main())
