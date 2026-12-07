"""Gate and run one D072 PEC/FREE pair against the sealed P55EH results."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
EH = HERE.with_name('P55EH_D072_ONLINE_CACHE_20261130')
EI = HERE.with_name('P55EI_D072_CACHE_MICROBENCH_FIX1_20261130')
EH_MANIFEST = 'fc8be2c5be30a788ac231e39c6bfecc5846780dcd06fad4e8dacc5afd33f1dbb'
EI_MANIFEST = 'dd0d7ca55b2a96e76fe3800bc03a5bb5cfbc69543d521c48cff3ff62cbab3e5b'
BASELINE_ARCHIVE = 'P55EH_D072_ONLINE_CACHE_RESULTS.zip'
BASELINE_SHA256 = 'cd9b18f9d598605390274e9bb2a1c3fed1bd5b0f4253e5302a998e2a152e268b'
BASE = Path(os.environ.get("JEFIPIC_DATA_GENERATION", "data_generation")).expanduser().resolve()
RESULTS = BASE/'V036_farfield_distance_observation_scaling_V2'/'V036_P54_25K_ONLINE_PILOT'
BENCHMARK_ROOT = RESULTS/'p55ej_d072_stable_knots'
BENCHMARK_ARCHIVE = 'P55EJ_D072_STABLE_KNOTS_RESULTS.zip'
ONLINE_ROOT = RESULTS/'p55ej_d072_online'
ARCHIVE = 'P55EJ_D072_ONLINE_RESULTS.zip'
GATE = 'EJ_BENCHMARK_GATE.json'
ANCHORS = (64, 256, 599)
TARGET = 0.20


class BenchmarkGateError(RuntimeError):
    """The selected microbenchmark does not authorize the online pair."""


def dependencies():
    if str(EH) not in sys.path:
        sys.path.insert(1, str(EH))
    import run_online_cache as eh

    if Path(eh.__file__).resolve().parent != EH:
        raise eh.EvidenceError('Unexpected P55EH online driver')
    return eh


def read_archive(path):
    """Require exact ZIP members and their checksum catalog before accepting receipts."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise BenchmarkGateError(f'Invalid ZIP member or CRC: {path}')
        data = {name:archive.read(name) for name in names}
    catalog = json.loads(data.pop('RESULT_CATALOG.json'))
    if set(data) != set(catalog) or any(hashlib.sha256(value).hexdigest() != catalog[name]
                                       for name,value in data.items()):
        raise BenchmarkGateError(f'Archive differs from its SHA256 catalog: {path}')
    return data


def latest_benchmark():
    reports = sorted(path for path in BENCHMARK_ROOT.glob('report_*') if path.is_dir())
    if not reports:
        raise BenchmarkGateError(f'Run the P55EJ CIC microbenchmark first: {BENCHMARK_ROOT}')
    return reports[-1]/BENCHMARK_ARCHIVE


def valid_fraction(value, minimum, *, strict=False):
    return (type(value) in (int,float) and math.isfinite(value)
            and (value > minimum if strict else value >= minimum) and value <= 1.)


def verify_anchor_timing(timing, gate, case_id, gpu_uuid):
    for name,value in (('status','P55EJ_CIC_MEASUREMENTS_COMPLETE'),('case_id',case_id),
                       ('coarse_steps',list(ANCHORS))):
        if timing.get(name) != value:
            raise BenchmarkGateError(f'Microbenchmark timing record differs on {name}')
    anchors = timing['anchors']
    if (timing['GPU']['uuid'] != gpu_uuid or tuple(a['coarse_step'] for a in anchors) != ANCHORS
            or tuple(a['observation_count'] for a in anchors) != (2728,2728,2792)
            or timing['stable_build']['details']['patched_template_count'] != gate['patched_template_count']):
        raise BenchmarkGateError('Microbenchmark GPU, anchors or CIC coverage differs')
    totals = {'BLOCK_COUNT':0.,'STABLE':0.}
    for anchor in anchors:
        step = str(anchor['coarse_step'])
        if (not all(anchor.get(key) is True for key in ('passed','archived_ids_equal','pointwise_passed',
                                                       'fallback_reconciled'))
                or anchor['excluded_history_stress']['passed'] is not True
                or sum(anchor['recovered_pairs_Jx_Jy_Jz']) != gate['recovered_pairs_by_step'][step]):
            raise BenchmarkGateError(f'Unqualified exact and causal CIC anchor {step}')
        pairs = []
        for repeat in (1,2,3):
            rows = [row for row in anchor['full_query_wall_trials'] if row['round']==repeat]
            if (len(rows)!=2 or {row['method'] for row in rows} != set(totals)
                    or not all(row['six_components']['passed'] is True for row in rows)):
                raise BenchmarkGateError(f'Missing or non-equivalent paired trial at {step}/{repeat}')
            wall = {row['method']:float(row['query_wall_s']) for row in rows}
            if not all(math.isfinite(value) and value > 0. for value in wall.values()):
                raise BenchmarkGateError(f'Invalid query wall time at {step}/{repeat}')
            if all(row.get('GPU_activity',{}).get('status')=='NO_FOREIGN_GPU_ACTIVITY_SAMPLED' for row in rows):
                pairs.append(wall)
        if (len(pairs)!=gate['clean_pairs_by_step'][step] or len(pairs)<2
                or sum(row['STABLE'] < row['BLOCK_COUNT'] for row in pairs)<=len(pairs)/2):
            raise BenchmarkGateError(f'Insufficient qualified speed replicates at {step}')
        median = {key:float(np.median([row[key] for row in pairs])) for key in totals}
        reduction = 1.-median['STABLE']/median['BLOCK_COUNT']
        if not math.isclose(reduction,gate['median_improvements_by_step'][step],rel_tol=0.,abs_tol=1e-12):
            raise BenchmarkGateError(f'Microbenchmark median reduction differs at {step}')
        for key in totals:
            totals[key] += median[key]
    reduction = 1.-totals['STABLE']/totals['BLOCK_COUNT']
    if reduction<TARGET or not math.isclose(reduction,gate['aggregate_query_reduction_fraction'],
                                             rel_tol=0.,abs_tol=1e-12):
        raise BenchmarkGateError('Microbenchmark trial timings do not reproduce the aggregate 20% reduction')


def authorize(path, release_sha, case_id, gpu_uuid):
    if not path.is_file():
        raise BenchmarkGateError(f'The selected microbenchmark has no sealed result ZIP: {path}')
    raw = read_archive(path)
    required = {GATE,'RUN_SCOPE.json','SOURCE_AND_CAUSAL_AUDIT.json','QUERY_TIMING.json'}
    if not required.issubset(raw):
        raise BenchmarkGateError('The selected microbenchmark lacks a complete gate receipt. '
                                 f'Inspect the preflight or failure report in {path}.')
    gate = json.loads(raw[GATE])
    scope = json.loads(raw['RUN_SCOPE.json'])
    source = json.loads(raw['SOURCE_AND_CAUSAL_AUDIT.json'])
    checks = (gate.get('schema_version') == 1, gate.get('status') == 'P55EJ_READY_FOR_ONLINE',
              gate.get('online_authorized') is True, gate.get('candidate') == 'STABLE',
              gate.get('coarse_steps') == list(ANCHORS), gate.get('GPU',{}).get('uuid') == gpu_uuid,
              str(gate.get('GPU',{}).get('index')) == '0', gate.get('case_id') == case_id,
              gate.get('delivery_manifest_SHA256') == release_sha,
              gate.get('query_timing_SHA256') == hashlib.sha256(raw['QUERY_TIMING.json']).hexdigest(),
              gate.get('source_audit_SHA256') == hashlib.sha256(raw['SOURCE_AND_CAUSAL_AUDIT.json']).hexdigest(),
              gate.get('all_pointwise_parity') is True, gate.get('all_fallback_reconciled') is True,
              gate.get('all_causal') is True, gate.get('all_anchors_majority_wins') is True,
              source.get('status') == 'PASS_ORIGINAL_V032_CONTINUITY',
              source.get('fine_intervals_checked') == 2400, scope.get('exit_code') == 0,
              valid_fraction(gate.get('aggregate_query_reduction_fraction'), TARGET))
    pairs = gate.get('clean_pairs_by_step', {})
    improvements = gate.get('median_improvements_by_step', {})
    recovered = gate.get('recovered_pairs_by_step', {})
    patched = gate.get('patched_template_count')
    anchors = {str(step) for step in ANCHORS}
    if (not all(checks) or set(pairs) != anchors or set(improvements) != anchors or set(recovered) != anchors
            or type(patched) is not int or patched<1
            or not all(type(value) is int and value >= 2 for value in pairs.values())
            or not all(type(value) is int and value >= 0 for value in recovered.values())
            or sum(recovered.values())<1
            or not all(valid_fraction(value,0.,strict=True) for value in improvements.values())):
        raise BenchmarkGateError(f'This benchmark did not meet the same-GPU precision, causality and 20% gate: {path}')
    verify_anchor_timing(json.loads(raw['QUERY_TIMING.json']),gate,case_id,gpu_uuid)
    return gate


def prepare(eh):
    release_sha = eh.verify_package(HERE)
    eh.verify_package(EH,EH_MANIFEST)
    eh.verify_package(EI,EI_MANIFEST)
    ec, cfg, initial, window, near, _, _, _, eh_identity = eh.prepare()
    if str(EI) not in sys.path:
        sys.path.insert(1,str(EI))
    from eh_compare import branch_quality, check_stream_shapes

    baseline_path = HERE/'evidence'/BASELINE_ARCHIVE
    eh.verify_file(baseline_path,BASELINE_SHA256)
    data = read_archive(baseline_path)
    scope = json.loads(data['RUN_SCOPE.json'])
    compare = json.loads(data['D072_ONLINE_CACHE_REPORT.json'])
    if (scope.get('status') != 'P55EH_ONLINE_PAIR_MATCHED_P55EC' or scope['execution_exit_code'] != 0
            or compare.get('all_pass') is not True or json.loads(data['IDENTITY.json']) != eh_identity):
        raise eh.EvidenceError('Archived P55EH pair differs from its live sealed case')
    raw, seals = {}, {}
    for branch in eh.BRANCHES:
        seal = json.loads(data[f'{branch}/COMPLETE.json'])
        observation = data[f'{branch}/OBSERVABLES.npz']
        if (seal.get('status') != 'D072_CACHED_ONLINE_BRANCH_COMPLETE' or seal.get('branch') != branch
                or seal['identity'] != eh_identity or str(seal['GPU']['index']) != '0'
                or seal['observations_sha256'] != hashlib.sha256(observation).hexdigest()
                or seal['prefix_SHA256'] != hashlib.sha256(data[f'{branch}/{eh.GATE}']).hexdigest()
                or seal['gpu_activity_SHA256'] != hashlib.sha256(data[f'{branch}/GPU_ACTIVITY.json']).hexdigest()
                or json.loads(data[f'{branch}/{eh.GATE}']).get('passed') is not True):
            raise eh.EvidenceError(f'Archived P55EH {branch} baseline or seal differs')
        with np.load(io.BytesIO(observation),allow_pickle=False) as rows:
            raw[branch] = dict(rows)
        check_stream_shapes(raw[branch],cfg,near,branch)
        if not branch_quality(raw[branch],seal,cfg,branch,seal)['pass']:
            raise eh.EvidenceError(f'Archived P55EH {branch} physical checks differ')
        seals[branch] = seal
    gpu_uuid = seals['PEC']['GPU']['uuid']
    if seals['FREE']['GPU']['uuid'] != gpu_uuid:
        raise eh.EvidenceError('P55EH PEC/FREE do not refer to one physical device')
    identity = dict(P55EH=eh_identity, delivery_SHA256=release_sha, baseline_SHA256=BASELINE_SHA256,
                    P55EI_manifest_SHA256=EI_MANIFEST, GPU_uuid=gpu_uuid, coarse_steps=778,
                    EC_case_id=cfg['case_id'], CIC='STABLE', wall='FOLDED')
    return ec, cfg, initial, window, near, raw, seals, identity


def worker(eh, branch, out):
    started = perf_counter()
    _, cfg, initial, _, near, _, _, identity = prepare(eh)
    job = eh.read(out/'JOB.json')
    gpu = job['GPU']
    if (job['identity'] != identity or job['branch'] != branch or gpu['uuid'] != identity['GPU_uuid']
            or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu['uuid']):
        raise eh.EvidenceError('EJ worker identity or physical device differs from its controller')
    bench = Path(job['benchmark_result'])
    eh.verify_file(bench,job['benchmark_result_SHA256'])
    authorize(bench,identity['delivery_SHA256'],cfg['case_id'],gpu['uuid'])
    verified = perf_counter()
    runtime = BASE/'JefiPIC_Benchmark_A_Gate3_A0v004_refinedPEC_v008'/'v023_runtime'
    sys.path[:0] = [str(BASE/'JefiPIC-charge_conservation'), str(runtime), str(runtime/'vendor/local_fdtd')]
    from kit import Monitor, cu_context

    cp = cu_context(out,gpu,eh.STARTUP_GIB)
    context_wall = perf_counter()-verified
    from ej_online import run

    guard = Monitor(cp)

    def checkpoint(evidence):
        eh.dump(out/eh.GATE,evidence)
        print(f'P55EJ {branch} {evidence["status"]}: {out/eh.GATE}',flush=True)

    arrays, diagnostics = run(cfg,initial,near,branch,guard,checkpoint=checkpoint)
    cp.cuda.Stream.null.synchronize()
    if not (out/eh.GATE).is_file() or eh.read(out/eh.GATE).get('passed') is not True:
        raise eh.NumericalGateError(f'P55EJ {branch} same-history parity failed')
    start_output = perf_counter()
    tmp = out/'OBSERVABLES.tmp.npz'
    np.savez_compressed(tmp,**arrays)
    tmp.replace(out/eh.OBS)
    observables_sha = eh.sha(out/eh.OBS)
    eh.dump(out/'COMPLETE.json',dict(status='D072_CACHED_ONLINE_BRANCH_COMPLETE', branch=branch,
            identity=identity, observations_sha256=observables_sha,prefix_SHA256=eh.sha(out/eh.GATE),
            GPU=gpu,GPU_monitor=guard.report(),input_verification_wall_s=verified-started,
            cuda_context_wall_s=context_wall,write_wall_s=perf_counter()-start_output,
            worker_wall_seconds=perf_counter()-started,**diagnostics))
    return 0


def launch(eh, folder, report, branch, identity, benchmark, scope, artifacts):
    final = folder/branch
    if final.exists():
        artifacts[branch] = final
        scope['reused_cached_branches'].append(branch)
        return eh.validate_evidence(final,identity,branch)

    gpu = eh.get_gpu(report,branch)
    if gpu['uuid'] != identity['GPU_uuid'] or str(gpu['index']) != '0':
        raise eh.ResourceBlocked('Online run requires the same GPU0 UUID as both sealed results')
    attempt = folder/f'{branch}_attempt_{eh.stamp()}'
    attempt.mkdir()
    artifacts[branch] = attempt
    eh.dump(attempt/'JOB.json',dict(identity=identity,branch=branch,GPU=gpu,benchmark_result=str(benchmark),
                                   benchmark_result_SHA256=eh.sha(benchmark)))
    from ef_activity import run_monitored

    cmd = [sys.executable,'-B','-u',str(HERE/'run_online_ej.py'),'--worker',branch,'--out',str(attempt)]
    scope['launched_new_cached_branches'].append(branch)
    started = perf_counter()
    code = run_monitored(cmd,gpu,attempt,eh.PARENTS['BW']/'gpu_activity.py',eh)
    process_wall = perf_counter()-started
    scope[f'{branch}_worker_exit'] = code
    if code:
        error = {3:eh.NumericalGateError, 4:eh.ResourceBlocked, 5:eh.EvidenceError}.get(code,RuntimeError)
        log = attempt/'WORKER.log'
        if log.is_file():
            print('\n'.join(log.read_text(encoding='utf-8',errors='replace').splitlines()[-35:]),flush=True)
        raise error(f'P55EJ {branch} worker exit {code}: {log}')
    seal, activity = eh.read(attempt/'COMPLETE.json'),eh.read(attempt/'GPU_ACTIVITY.json')
    seal.update(gpu_activity_SHA256=eh.sha(attempt/'GPU_ACTIVITY.json'), GPU_activity=activity['overall'],
                GPU_activity_by_phase=eh.timing_activity(seal,activity), process_wall_s=process_wall)
    eh.dump(attempt/'COMPLETE.json',seal)
    result = eh.validate_evidence(attempt,identity,branch)
    attempt.rename(final)
    artifacts[branch] = final
    return result


def report_against_eh(cfg, window, near, old, old_seals, new, new_seals):
    from eh_compare import make_report

    report, passed = make_report(cfg,window,near,old,old_seals,new,new_seals)
    report['status'] = 'P55EJ_ONLINE_PARITY_PASS' if passed else 'P55EJ_ONLINE_PARITY_FAIL'
    report['reference'] = 'sealed P55EH_D072_ONLINE_CACHE_RESULTS.zip'
    for branch, section in report['branches'].items():
        timing = section['timing']
        timing['P55EH_GPU'] = timing.pop('P55EC_GPU')
        timing['P55EH_sampled_memory'] = timing.pop('P55EC_sampled_memory')
        timing.pop('P55EC_activity_telemetry')
        timing['P55EH_activity_telemetry'] = old_seals[branch]['GPU_activity']
        timing['P55EH_activity_by_phase'] = old_seals[branch]['GPU_activity_by_phase']
        for phase in timing['phases'].values():
            phase['P55EH_s'] = phase.pop('P55EC_s')
    surface=report['surface']
    surface['local_surface_pointwise_comparison'] = 'UNAVAILABLE_FROM_P55EH_ARCHIVE'
    for key in ('max_surface_transfer_gate_ratio','max_mapper_defects'):
        surface[key]['P55EH'] = surface[key].pop('P55EC')
    delta = report['post_feedback_PEC_minus_FREE_momentum']
    if delta is not None:
        delta['P55EH_peak_by_species_xyz'] = delta.pop('P55EC_peak_by_species_xyz')
    return report, passed


def controller(eh, benchmark, run_requested):
    import fcntl

    start = perf_counter()
    out = ONLINE_ROOT/f'report_{eh.stamp()}'
    out.mkdir(parents=True)
    artifacts = {}
    scope = dict(status='INPUT_OR_EXECUTION_FAILURE',run_requested=run_requested,
                 launched_new_cached_branches=[],reused_cached_branches=[],P55EH_baseline_reruns=0,
                 WarpX_runs=0,dense_per_step_output_files=0,validation_scope='New stable CIC and folded wall vs sealed P55EH')
    code = 2
    try:
        ec,cfg,_,window,near,original,original_seals,identity = prepare(eh)
        benchmark = (benchmark or latest_benchmark()).resolve()
        gate = authorize(benchmark,identity['delivery_SHA256'],cfg['case_id'],identity['GPU_uuid'])
        eh.dump(out/'IDENTITY.json',identity)
        eh.dump(out/'BENCHMARK_AUTHORIZATION.json',dict(microbenchmark=benchmark,
                sha256=eh.sha(benchmark), gate=gate))
        if os.environ.get('GPU_ID') != '0':
            raise eh.ResourceBlocked('Set GPU_ID=0 to select the qualified physical device')
        if run_requested:
            key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
            folder = ONLINE_ROOT/f'experiment_{key}'
            folder.mkdir(exist_ok=True)
            with (folder/'LOCK').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                data,seals = {},{}
                for branch in eh.BRANCHES:
                    data[branch],seals[branch] = launch(eh,folder,out,branch,identity,benchmark,scope,artifacts)
                    ec.validate_reference(data[branch],cfg['particles_per_species'],779,778,
                                          np.asarray(cfg['probes_m']),cfg['dt_s'])
                    ec.validate_near(data[branch],near,cfg['dt_s'])
                    scope[f'{branch}_completed'] = True
                report,passed = report_against_eh(cfg,window,near,original,original_seals,data,seals)
                eh.dump(out/'D072_ONLINE_STABLE_KNOTS_REPORT.json',report)
                scope['status'],code = report['status'],0 if passed else 3
        else:
            scope['status'],code = 'P55EJ_ONLINE_AUTHORIZED_ONLY',0
    except BenchmarkGateError as exc:
        scope.update(status='P55EJ_ONLINE_BLOCKED_BY_MICROBENCHMARK',error=str(exc))
        code = 3
        print(str(exc),flush=True)
    except KeyboardInterrupt:
        scope.update(status='INTERRUPTED',error='Interrupted from terminal')
        code = 130
    except Exception as exc:
        code,label = eh.status(exc)
        scope.update(status=label,error=repr(exc))
        traceback.print_exc()
    finally:
        eh.dump(out/'RUN_SCOPE.json',dict(execution_exit_code=code,
                report_wall_before_pack_s=perf_counter()-start,**scope))
        eh.ARCHIVE = ARCHIVE
        eh.pack(out,artifacts)
    print(f'{scope["status"]}\nPYTHON_EXIT_CODE: {code}',flush=True)
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--benchmark-zip',type=Path)
    parser.add_argument('--worker',choices=('PEC','FREE'),help=argparse.SUPPRESS)
    parser.add_argument('--out',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    eh = dependencies()
    if args.worker is None:
        return controller(eh,args.benchmark_zip,args.run)
    try:
        return worker(eh,args.worker,args.out)
    except BenchmarkGateError as exc:
        print(str(exc),flush=True)
        return 3
    except Exception as exc:
        traceback.print_exc()
        return eh.status(exc)[0]


if __name__ == '__main__':
    raise SystemExit(main())
