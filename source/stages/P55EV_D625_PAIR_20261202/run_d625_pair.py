"""Measure one standalone D625 unified-G4 / WarpX pair on one H100."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from ev_launch import launch
from ev_results import analyze_pair, read_prior


HERE = Path(__file__).resolve().parent
V036 = HERE.parents[1]
ES = HERE.with_name('P55ES_DISTANCE_CURVE_20261202')
ROOT = V036 / 'V036_P54_25K_ONLINE_PILOT/p55ev_d625_pair'
ARCHIVE = 'P55EV_D625_PAIR_RESULTS.zip'
ES_PIN = '8060b2e1d636d00c482c4898b003b660ecb86bf1297420e460c8e2a958207b5d'
PRIOR = HERE / 'evidence/P55ES_DISTANCE_CURVE_RESULTS.zip'
OBS = 'OBSERVABLES.npz'
TAG = 'D625'


class ChildStopped(RuntimeError):
    def __init__(self, arm, returncode, log):
        super().__init__(f'{arm} worker exited {returncode}. Read {log}')
        self.exit_code = returncode if returncode in (3, 4, 130) else 2


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify_package(folder, pin=None):
    manifest = folder / 'MANIFEST.json'
    fingerprint = digest(manifest)
    if pin is not None and fingerprint != pin:
        raise ValueError(f'Package manifest differs from the registered version: {manifest}')
    for name, record in read_json(manifest)['files'].items():
        path = (folder / name).resolve()
        if folder not in path.parents or digest(path) != record['sha256']:
            raise ValueError(f'Installed package member differs: {path}')
    return fingerprint


def load_inputs():
    release = verify_package(HERE)
    verify_package(ES, ES_PIN)
    sys.path.insert(1, str(ES))
    import run_distance_curve as es

    if Path(es.__file__).resolve() != ES / 'run_distance_curve.py':
        raise ValueError('The P55ES launcher was shadowed')
    _, ep, original = es.dependencies()
    cases, _, _, _, emission, model = es.load_evidence()
    case, times = cases[TAG]
    prior = read_prior(PRIOR)
    if case != prior['case'] or not np.array_equal(times, prior['times']):
        raise ValueError('The installed D625 plan differs from the original measured case/clock')
    return es, ep, original, release, case, times, emission, model, prior


def identity(es, base, release, case, times):
    registered = es.job_identity(base, ES_PIN, {TAG: (case, times)}, [TAG])
    return dict(registered, case_id='P55EV:D625:STANDALONE_PEC_PAIR', EV_manifest_sha256=release)


def worker(args):
    es, ep, original, release, case, times, _, _, _ = load_inputs()
    if args.warpx_worker:
        return es.warp_worker(ep, original, args.warpx_worker)

    from ep_plan import check_live_source_case

    out = args.g4_worker
    job = es.worker_job(ep, out)
    prepared = ep.prepare

    def d625_only():
        ek, eh, cfg, initial, near, _, reference, receipt, base = prepared()
        registered = identity(es, base, release, case, times)
        check_live_source_case(cfg, case)
        if job['identity'] != registered or job['labels'] != [TAG]:
            raise ValueError('The G4 worker is restricted to the registered D625 probe')
        cfg = dict(cfg, probes_m=case['probes_m'])
        replay = es.Replays({TAG: (case, times)}, [TAG])
        return ek, eh, cfg, initial, near, replay, reference, receipt, registered

    ep.prepare = d625_only
    try:
        return ep.worker(out)
    finally:
        ep.prepare = prepared


def check_executable(es, ep, report, prior):
    sys.path[:0] = [str(es.DL), str(es.CA)]
    import warpx_driver as wx

    if Path(wx.__file__).resolve() != es.DL / 'warpx_driver.py':
        raise ValueError('The registered native WarpX driver was shadowed')
    binary, origin = wx.find_executable(V036)
    executable_hash = ep.digest(binary)
    if executable_hash != prior['WarpX_executable_sha256']:
        raise ValueError('CUDA WarpX binary differs from the P55ES D625 executable')
    write_json(report / 'WARPX_EXECUTABLE.json', dict(path=str(binary), origin=origin, sha256=executable_hash))


def run_arm(ep, eh, report, arm, gpu, cores, job, scope):
    out = report / arm
    out.mkdir()
    write_json(out / 'JOB.json', dict(job, GPU=gpu, CPU_cores=cores))
    scope['attempted_arms'].append(arm)
    runtime = launch(HERE / 'run_d625_pair.py', ep, eh, out,
                     '--g4-worker' if arm == 'G4' else '--warpx-worker', gpu, cores)
    if runtime['returncode'] != 0:
        raise ChildStopped(arm, runtime['returncode'], out / 'WORKER.log')
    return out, runtime


def verify_g4(ep, out, runtime, registered, case, times):
    seal = ep.read(out / 'WORKER.json')
    method = seal['method']
    replays = method['delayed_probe']['by_distance']
    if (seal['status'] != 'P55EP_G4_WORKER_COMPLETE' or seal['identity'] != registered
            or seal['pid'] != runtime['pid'] or seal['GPU']['uuid'] != runtime['GPU']['uuid']
            or seal['source_steps'] != 778 or seal['quality']['passed'] is not True
            or set(replays) != {TAG} or method['local_updates'] != 1557 or method['surface_frames'] != 778
            or method['continuity']['samples'] != 3112 or method['passive_p3_evaluated'] is not False):
        raise ep.QualityError('Standalone G4 source, continuity, or single-probe identity failed')
    single = replays[TAG]
    checks = single['tight_cutoff_six_component_parity']
    if (single['status'] != 'D625_G4_TF4_CAUSAL_COVERAGE_PASS' or single['output_frames'] != 164
            or single['last_volume_tick'] != 3112 or single['last_finalized_surface_tick'] != 3108
            or len(checks) != 3 or not all(row['incident']['passed'] and row['scatter']['passed'] for row in checks)):
        raise ep.QualityError('The D625 G4/TF4 causal replay did not pass')
    data = load_observables(ep, out, seal)
    if (not np.array_equal(data['D625_time_s'], times)
            or not np.array_equal(data['D625_point_m'], case['probes_m'])):
        raise ep.QualityError('The G4 single-probe point or clock differs from the original D625')
    for key in ('fields_SI', 'incident_SI', 'scattered_SI'):
        values = data[f'D625_{key}']
        if values.shape != (164, 1, 6) or not np.isfinite(values).all():
            raise ep.QualityError(f'Invalid D625 G4 wave array: {key}')
    return data, seal, single


def load_observables(ep, out, seal):
    path = out / OBS
    if ep.digest(path) != seal['observations_sha256']:
        raise ValueError(f'Worker observables hash differs: {path}')
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def run_pair(es, ep, eh, report, gpu, cores, base, original, release, case, times, prior, scope):
    import fcntl
    from distance_evidence import align_warpx

    registered = identity(es, base, release, case, times)
    before = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, cores)
        es.ROOT.mkdir(parents=True, exist_ok=True)
        with (es.ROOT / f'active_{gpu["uuid"]}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            folder, g4_runtime = run_arm(ep, eh, report, 'G4', gpu, cores,
                                         dict(identity=registered, labels=[TAG]), scope)
            g4, seal, single = verify_g4(ep, folder, g4_runtime, registered, case, times)
            scope['completed_arms'].append('G4')
            folder, wx_runtime = run_arm(ep, eh, report, 'WARPX', gpu, cores,
                                         dict(label=TAG, case=case, recipe_SHA256=original), scope)
            wx = ep.read(folder / 'COMPLETE.json')
            if (wx['case'] != case or wx['label'] != TAG or wx['initial_arena_bytes'] != es.WARPX_ARENA_BYTES
                    or wx['executable_sha256'] != prior['WarpX_executable_sha256']
                    or wx['input_sha256'] != prior['archived_warpx_input_sha256']):
                raise ValueError('The native WarpX receipt differs from the registered D625 workload')
            telemetry = wx['telemetry']
            activity = telemetry['GPU_activity_check']
            if activity['telemetry']['uuid'] != gpu['uuid'] or telemetry['native_exit_code'] != 0:
                raise ValueError('WarpX GPU UUID or native exit differs from the selected run')
            wave, mask, count = align_warpx(case, times, load_observables(ep, folder, wx))
            if count != wx['count_audit']:
                raise ValueError('WarpX count audit differs from the archived worker calculation')
            scope['completed_arms'].append('WARPX')
    finally:
        os.sched_setaffinity(0, before)

    wx_runtime.update(native_wall_s=telemetry['wall_s'], peak_sampled_GPU_GiB=telemetry['GPU_solver_sampled_peak_GiB'],
                      activity=activity, clean=activity['timing_gpu_clean'], native_pid=telemetry['solver_pid'])
    total = g4['D625_fields_SI']
    result = analyze_pair(case, times, prior, total, wave, count, g4_runtime, wx_runtime)
    result.update(G4_worker_wall_breakdown_s=seal['wall'], G4_single_receiver_replay=single,
                  G4_source_quality=seal['quality'], WarpX_native=wx['native'])
    ep.dump(report / 'D625_PAIR_REPORT.json', result)
    np.savez_compressed(report / 'D625_MATCHED_FIELDS.npz', time_s=times, point_m=case['probes_m'],
                        G4_total_SI=total, G4_incident_SI=g4['D625_incident_SI'],
                        G4_scattered_SI=g4['D625_scattered_SI'], WarpX_total_SI=wave,
                        count_preserving_frames=mask)
    return result


def pack(report):
    files = {path.relative_to(report).as_posix(): path for path in report.rglob('*')
             if path.is_file() and path.suffix in ('.json', '.npz', '.log') and not path.name.endswith('.tmp.npz')}
    catalog = report / 'RESULT_CATALOG.json'
    write_json(catalog, {name: digest(path) for name, path in sorted(files.items())})
    output = report / ARCHIVE
    temporary = output.with_suffix('.zip.partial')
    with ZipFile(temporary, 'x', ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.write(catalog, catalog.name)
    temporary.replace(output)
    return output


def controller(run):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    report = ROOT / ('report_' + stamp)
    report.mkdir(parents=True)
    scope = dict(run_requested=run, attempted_arms=[], completed_arms=[], new_distance_mm=625,
                 archived_distance_mm=[224, 320, 650, 700], new_large_per_step_files=0)
    code, status = 2, 'P55EV_INPUT_OR_EXECUTION'
    ep = None
    try:
        es, ep, original, release, case, times, emission, model, prior = load_inputs()
        _, eh, _, _, _, _, reference, _, base = ep.prepare()
        gpu = eh.get_gpu(report)
        budget = es.WARPX_START_GIB[625]
        if gpu['name'] != model or gpu['free_GiB'] < budget:
            raise ep.TimingError(f'D625 requires {model} and {budget:g} GiB free at startup')
        historical = reference[3]['CPU_cores']
        allowed = sorted(os.sched_getaffinity(0))
        cores = historical if set(historical).issubset(allowed) else allowed[:8]
        if len(cores) != 8:
            raise ep.TimingError('The registered timing workload uses eight CPU cores')
        check_executable(es, ep, report, prior)
        ep.dump(report / 'D625_PLAN.json', dict(case=case, times_s=times, emission_window_s=emission,
                G4_PEC_source_steps=778, G4_receivers_per_run=1, GPU=gpu, CPU_cores=cores,
                WarpX_start_free_GiB=budget, runtime_reserve_GiB=8, WarpX_initial_arena_bytes=es.WARPX_ARENA_BYTES,
                P55ES_manifest_sha256=original, EV_manifest_sha256=release,
                order=['G4', 'WARPX'], archived_other_distances=prior['archived_rows'], source_changed=False))
        code, status = 0, 'P55EV_PREFLIGHT_READY'
        print(status, gpu['uuid'], flush=True)
        if run:
            result = run_pair(es, ep, eh, report, gpu, cores, base, original, release, case, times, prior, scope)
            status = result['status']
            if not (result['electric_gate_passed'] and result['strict_particle_count_passed']):
                code = 3
            elif not result['qualified_timing']:
                code = 4
    except ChildStopped as exc:
        code = exc.exit_code
        scope['error'] = str(exc)
        status = 'P55EV_WORKER_STOPPED'
        print(exc, flush=True)
    except BlockingIOError:
        code, status = 5, 'P55EV_ACTIVE_GPU_LOCK'
    except KeyboardInterrupt:
        code, status = 130, 'P55EV_INTERRUPTED'
    except Exception as exc:
        code = 2 if ep is None else ep.error_code(exc)
        status = {2: 'P55EV_INPUT_OR_EXECUTION', 3: 'P55EV_NUMERICAL', 4: 'P55EV_RESOURCES'}[code]
        scope['error'] = str(exc)
        traceback.print_exc()
    finally:
        write_json(report / 'RUN_SCOPE.json', dict(scope, execution_exit_code=code, status=status))
        print(f'{status}\nPYTHON_EXIT_CODE: {code}\nRESULT_ZIP: {pack(report)}', flush=True)
    return code


def interrupted(signum, _frame):
    raise KeyboardInterrupt(signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='check the installed sources, original D625 plan and GPU')
    mode.add_argument('--run', action='store_true', help='run the G4/WarpX D625 pair on GPU_ID')
    mode.add_argument('--g4-worker', type=Path, help=argparse.SUPPRESS)
    mode.add_argument('--warpx-worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ('SIGTERM', 'SIGHUP'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupted)
    if args.g4_worker or args.warpx_worker:
        try:
            return worker(args)
        except KeyboardInterrupt:
            return 130
        except Exception as exc:
            traceback.print_exc()
            ep = sys.modules.get('run_g4_d320')
            return ep.error_code(exc) if ep is not None else 2
    return controller(args.run)


if __name__ == '__main__':
    raise SystemExit(main())
