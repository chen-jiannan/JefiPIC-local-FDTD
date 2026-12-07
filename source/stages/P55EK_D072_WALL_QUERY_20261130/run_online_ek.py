"""Run one authorized D072 PEC branch and reuse the exact archived P55EJ FREE."""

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
from zipfile import BadZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
EJ = HERE.with_name('P55EJ_D072_STABLE_KNOTS_20261130')
EJ_MANIFEST = 'ea0b22704455ba3ddddf7baf61beda013cfeaebee14bef38981639dad13e583a'
REFERENCE = 'P55EJ_D072_ONLINE_RESULTS.zip'
REFERENCE_SHA256 = '8508c5179eac3dccaa9aa2b120c68c6a9dd235ef3750aab932b704b4b1c12f7e'
BASE = Path(os.environ.get("JEFIPIC_DATA_GENERATION", "data_generation")).expanduser().resolve()
RESULTS = BASE/'V036_farfield_distance_observation_scaling_V2'/'V036_P54_25K_ONLINE_PILOT'
BENCHMARK_ROOT = RESULTS/'p55ek_d072_wall_query'
BENCHMARK_ARCHIVE = 'P55EK_D072_WALL_QUERY_RESULTS.zip'
ONLINE_ROOT = RESULTS/'p55ek_d072_wall_online'
ARCHIVE = 'P55EK_D072_ONLINE_RESULTS.zip'
GATE = 'EK_BENCHMARK_GATE.json'
ANCHORS = (64,256,599)
SPEED_FLOOR = .05
CLEAN = 'NO_FOREIGN_GPU_ACTIVITY_SAMPLED'


class BenchmarkGateError(RuntimeError):
    """The selected benchmark cannot authorize a new PEC run."""


def dependencies():
    if str(EJ) not in sys.path:
        sys.path.insert(1,str(EJ))
    import run_online_ej as ej

    if Path(ej.__file__).resolve().parent != EJ:
        raise BenchmarkGateError('Unexpected P55EJ online driver')
    return ej,ej.dependencies()


def latest_benchmark():
    reports = sorted(path for path in BENCHMARK_ROOT.glob('report_*') if path.is_dir())
    if not reports:
        raise BenchmarkGateError(f'Run the P55EK wall-pair benchmark first: {BENCHMARK_ROOT}')
    return reports[-1]/BENCHMARK_ARCHIVE


def authorize(ej, path, release_sha, case_id, gpu_uuid):
    if not path.is_file():
        raise BenchmarkGateError(f'Missing sealed benchmark result: {path}')
    try:
        return checked_receipt(ej.read_archive(path),release_sha,case_id,gpu_uuid)
    except (OSError,KeyError,TypeError,ValueError,BadZipFile,ej.BenchmarkGateError) as exc:
        raise BenchmarkGateError(f'Invalid benchmark evidence in {path}: {exc}') from exc


def checked_receipt(raw, release_sha, case_id, gpu_uuid):
    required = {GATE,'RUN_SCOPE.json','SOURCE_AND_CAUSAL_AUDIT.json','QUERY_TIMING.json'}
    if not required.issubset(raw):
        raise BenchmarkGateError('Latest benchmark has no complete wall-pair gate. Review its report first.')
    gate = json.loads(raw[GATE])
    scope = json.loads(raw['RUN_SCOPE.json'])
    source = json.loads(raw['SOURCE_AND_CAUSAL_AUDIT.json'])
    timing = json.loads(raw['QUERY_TIMING.json'])
    candidate = gate.get('candidate')
    plan_sha = gate.get('boundary_plan_sha256')
    digest = lambda name:hashlib.sha256(raw[name]).hexdigest()
    checks = (gate.get('schema_version')==1,gate.get('status')=='P55EK_READY_FOR_PEC',
              gate.get('online_authorized') is True,candidate in ('STABLE','TANGENT'),
              gate.get('coarse_steps')==list(ANCHORS),gate.get('case_id')==case_id,
              gate.get('GPU',{}).get('uuid')==gpu_uuid,str(gate.get('GPU',{}).get('index'))=='0',
              gate.get('delivery_manifest_SHA256')==release_sha,
              gate.get('query_timing_SHA256')==digest('QUERY_TIMING.json'),
              gate.get('source_audit_SHA256')==digest('SOURCE_AND_CAUSAL_AUDIT.json'),
              gate.get('all_pointwise_parity') is True,gate.get('all_boundary_parity') is True,
              gate.get('all_causal') is True,scope.get('exit_code')==0,
              source.get('status')=='PASS_ORIGINAL_V032_CONTINUITY',source.get('fine_intervals_checked')==2400,
              timing.get('status')=='P55EK_WALL_MEASUREMENTS_COMPLETE',timing.get('case_id')==case_id,
              timing.get('GPU',{}).get('uuid')==gpu_uuid,timing.get('coarse_steps')==list(ANCHORS),
              timing.get('selection',{}).get('winner')==candidate,
              isinstance(plan_sha,str) and len(plan_sha)==64,
              timing.get('boundary_demand',{}).get('boundary_plan_sha256')==plan_sha)
    if not all(checks):
        raise BenchmarkGateError('Wall benchmark or numerical parity did not authorize a PEC run')
    anchors = timing['anchors']
    pairs_by_step = gate['clean_pairs_by_step']
    if (tuple(a['coarse_step'] for a in anchors)!=ANCHORS
            or set(pairs_by_step)!={str(step) for step in ANCHORS}):
        raise BenchmarkGateError('Wall timing record has unexpected anchor coverage')
    totals = {'BASELINE':0.,candidate:0.}
    majority = 0
    for anchor in anchors:
        step = str(anchor['coarse_step'])
        if anchor['observation_count']!=9702:
            raise BenchmarkGateError(f'Incomplete wall row count at {step}')
        clean_pairs = []
        for repeat in (1,2,3):
            rows = [x for x in anchor['pair_trials'] if x['round']==repeat and x['method'] in totals]
            if len(rows)!=2 or {row['method'] for row in rows}!=set(totals):
                raise BenchmarkGateError(f'Missing matched odd/even timing pair at {step}/{repeat}')
            if not all(row.get('required_parity_passed') is True for row in rows):
                raise BenchmarkGateError(f'Non-equivalent odd/even timing pair at {step}/{repeat}')
            durations = {row['method']:float(row['query_wall_s']) for row in rows}
            if not all(math.isfinite(value) and value>0 for value in durations.values()):
                raise BenchmarkGateError(f'Invalid odd/even query time at {step}/{repeat}')
            if all(row.get('GPU_activity',{}).get('status')==CLEAN for row in rows):
                clean_pairs.append(durations)
        if len(clean_pairs)<2 or len(clean_pairs)!=pairs_by_step[step]:
            raise BenchmarkGateError(f'Insufficient same-card timing at {step}')
        majority += sum(row[candidate]<row['BASELINE'] for row in clean_pairs)>len(clean_pairs)/2
        for arm in totals:
            totals[arm] += float(np.median([row[arm] for row in clean_pairs]))
    observed = 1.-totals[candidate]/totals['BASELINE']
    stated = gate['aggregate_query_reduction_fraction']
    if majority<2 or observed<=SPEED_FLOOR or not math.isclose(observed,stated,rel_tol=0.,abs_tol=1e-12):
        raise BenchmarkGateError('Qualified complete wall timing does not corroborate the speed gate')
    return gate


def prepare(ej, eh):
    release = eh.verify_package(HERE)
    eh.verify_package(EJ,EJ_MANIFEST)
    ec,cfg,initial,window,near,_,_,ej_identity = ej.prepare(eh)
    from eh_compare import branch_quality, check_stream_shapes

    path = HERE/'evidence'/REFERENCE
    eh.verify_file(path,REFERENCE_SHA256)
    data = ej.read_archive(path)
    scope = json.loads(data['RUN_SCOPE.json'])
    prior = json.loads(data['D072_ONLINE_STABLE_KNOTS_REPORT.json'])
    if (scope.get('status')!='P55EJ_ONLINE_PARITY_PASS' or scope.get('execution_exit_code')!=0
            or prior.get('all_pass') is not True or json.loads(data['IDENTITY.json'])!=ej_identity):
        raise eh.EvidenceError('Archived P55EJ differs from its sealed live case')
    raw,seals = {},{}
    for branch in eh.BRANCHES:
        seal = json.loads(data[f'{branch}/COMPLETE.json'])
        observations = data[f'{branch}/{eh.OBS}']
        verify = {'observations_sha256':eh.OBS,'prefix_SHA256':eh.GATE,'gpu_activity_SHA256':'GPU_ACTIVITY.json'}
        if (seal.get('status')!='D072_CACHED_ONLINE_BRANCH_COMPLETE' or seal.get('branch')!=branch
                or seal['identity']!=ej_identity or str(seal['GPU']['index'])!='0'
                or seal['GPU']['uuid']!=ej_identity['GPU_uuid']
                or any(seal[key]!=hashlib.sha256(data[f'{branch}/{member}']).hexdigest()
                       for key,member in verify.items())
                or json.loads(data[f'{branch}/{eh.GATE}']).get('passed') is not True):
            raise eh.EvidenceError(f'Preserved P55EJ {branch} observations or seal differ')
        with np.load(io.BytesIO(observations),allow_pickle=False) as rows:
            raw[branch] = dict(rows)
        check_stream_shapes(raw[branch],cfg,near,branch)
        if not branch_quality(raw[branch],seal,cfg,branch,seal)['pass']:
            raise eh.EvidenceError(f'Preserved P55EJ {branch} failed its physical audits')
        seals[branch] = seal
    from run_d072 import HERE as ec_root

    wx = ec_root/'evidence'/'WX168_PEC.npz'
    wx_sha = ej_identity['P55EH']['P55EC']['archived_reference_sha256']['WX168_PEC']['observations_sha256']
    eh.verify_file(wx,wx_sha)
    identity = dict(P55EJ=ej_identity, delivery_SHA256=release, baseline_SHA256=REFERENCE_SHA256,
                    GPU_uuid=ej_identity['GPU_uuid'], EC_case_id=cfg['case_id'], coarse_steps=778,
                    FREE_archived_observations_SHA256=seals['FREE']['observations_sha256'],
                    WarpX168_archived_observations_SHA256=wx_sha)
    return ec,cfg,initial,window,near,raw,seals,eh.read_npz(wx),identity


def selected_identity(base, gate):
    return dict(base, wall_route=gate['candidate'], boundary_plan_sha256=gate['boundary_plan_sha256'])


def worker(ej, eh, out):
    started = perf_counter()
    _,cfg,initial,_,near,_,_,_,base = prepare(ej,eh)
    job = eh.read(out/'JOB.json')
    gpu,benchmark = job['GPU'],Path(job['benchmark_result'])
    eh.verify_file(benchmark,job['benchmark_result_SHA256'])
    gate = authorize(ej,benchmark,base['delivery_SHA256'],cfg['case_id'],base['GPU_uuid'])
    identity = selected_identity(base,gate)
    if (job['identity']!=identity or job['branch']!='PEC' or str(gpu['index'])!='0'
            or gpu['uuid']!=identity['GPU_uuid'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu['uuid']):
        raise eh.EvidenceError('Live PEC identity or device differs from authenticated benchmark')
    verified = perf_counter()
    runtime = BASE/'JefiPIC_Benchmark_A_Gate3_A0v004_refinedPEC_v008'/'v023_runtime'
    sys.path[:0] = [str(BASE/'JefiPIC-charge_conservation'),str(runtime),str(runtime/'vendor/local_fdtd')]
    from kit import Monitor,cu_context

    cp = cu_context(out,gpu,eh.STARTUP_GIB)
    context_wall = perf_counter()-verified
    from ek_online import run

    guard = Monitor(cp)

    def checkpoint(evidence):
        eh.dump(out/eh.GATE,evidence)
        print(f'P55EK PEC {evidence["status"]}: {out/eh.GATE}',flush=True)

    arrays,diagnostics = run(cfg,initial,near,guard,mode=identity['wall_route'],
                             boundary_plan_sha256=identity['boundary_plan_sha256'],checkpoint=checkpoint)
    cp.cuda.Stream.null.synchronize()
    if not (out/eh.GATE).is_file() or eh.read(out/eh.GATE).get('passed') is not True:
        raise eh.NumericalGateError('P55EK PEC same-history online prefix failed')
    started_write = perf_counter()
    temp = out/'OBSERVABLES.tmp.npz'
    np.savez_compressed(temp,**arrays)
    temp.replace(out/eh.OBS)
    observations_sha = eh.sha(out/eh.OBS)
    eh.dump(out/'COMPLETE.json',dict(status='D072_CACHED_ONLINE_BRANCH_COMPLETE',branch='PEC',identity=identity,
            observations_sha256=observations_sha,prefix_SHA256=eh.sha(out/eh.GATE),GPU=gpu,
            GPU_monitor=guard.report(),input_verification_wall_s=verified-started,cuda_context_wall_s=context_wall,
            write_wall_s=perf_counter()-started_write,worker_wall_seconds=perf_counter()-started,**diagnostics))
    return 0


def launch(eh, folder, out, identity, benchmark, scope, artifacts):
    final = folder/'PEC'
    if final.exists():
        artifacts['PEC'] = final
        scope['reused_new_PEC'] = True
        return eh.validate_evidence(final,identity,'PEC')
    gpu = eh.get_gpu(out,'PEC')
    if gpu['uuid']!=identity['GPU_uuid'] or str(gpu['index'])!='0':
        raise eh.ResourceBlocked('Select the qualified H100 GPU0')
    attempt = folder/f'PEC_attempt_{eh.stamp()}'
    attempt.mkdir()
    artifacts['PEC'] = attempt
    eh.dump(attempt/'JOB.json',dict(identity=identity,branch='PEC',GPU=gpu,benchmark_result=str(benchmark),
                                   benchmark_result_SHA256=eh.sha(benchmark)))
    from ef_activity import run_monitored

    cmd = [sys.executable,'-B','-u',str(HERE/'run_online_ek.py'),'--worker','--out',str(attempt)]
    scope['launched_new_PEC'] = True
    started = perf_counter()
    code = run_monitored(cmd,gpu,attempt,eh.PARENTS['BW']/'gpu_activity.py',eh)
    process_wall = perf_counter()-started
    scope['PEC_worker_exit'] = code
    if code:
        error = {3:eh.NumericalGateError,4:eh.ResourceBlocked,5:eh.EvidenceError}.get(code,RuntimeError)
        log = attempt/'WORKER.log'
        if log.is_file():
            print('\n'.join(log.read_text(encoding='utf-8',errors='replace').splitlines()[-35:]),flush=True)
        raise error(f'P55EK PEC worker exit {code}: {log}')
    seal,activity = eh.read(attempt/'COMPLETE.json'),eh.read(attempt/'GPU_ACTIVITY.json')
    seal.update(gpu_activity_SHA256=eh.sha(attempt/'GPU_ACTIVITY.json'),GPU_activity=activity['overall'],
                GPU_activity_by_phase=eh.timing_activity(seal,activity),process_wall_s=process_wall)
    eh.dump(attempt/'COMPLETE.json',seal)
    result = eh.validate_evidence(attempt,identity,'PEC')
    attempt.rename(final)
    artifacts['PEC'] = final
    return result


def report_against_ej(ej,cfg,window,near,old,old_seals,pec,pec_seal,wx):
    from ec_report import field_metrics, interpolate

    current = {'PEC':pec,'FREE':old['FREE']}
    current_seals = {'PEC':pec_seal,'FREE':old_seals['FREE']}
    report,passed = ej.report_against_eh(cfg,window,near,old,old_seals,current,current_seals)
    report['status'] = 'P55EK_ONLINE_PARITY_PASS' if passed else 'P55EK_ONLINE_PARITY_FAIL'
    report['reference'] = 'sealed '+REFERENCE
    report['wall_route'] = pec_seal['identity']['wall_route']
    timings = report['branches']['PEC']['timing']
    for key in list(timings):
        if key.startswith('P55EH_'):
            timings[key.replace('P55EH_','P55EJ_',1)] = timings.pop(key)
    for phase in timings['phases'].values():
        phase['P55EJ_s'] = phase.pop('P55EH_s')
    free = report['branches']['FREE']
    free.pop('timing')
    free['reused_same_observations_sha256'] = old_seals['FREE']['observations_sha256']
    free['archived_only_worker_wall_s'] = old_seals['FREE']['worker_wall_seconds']
    surface = report['surface']
    surface['local_surface_pointwise_comparison'] = 'UNAVAILABLE_FROM_P55EJ_ARCHIVE'
    for key in ('max_surface_transfer_gate_ratio','max_mapper_defects'):
        surface[key]['P55EJ'] = surface[key].pop('P55EH')
    delta = report['post_feedback_PEC_minus_FREE_momentum']
    if delta is not None:
        delta['P55EJ_peak_by_species_xyz'] = delta.pop('P55EH_peak_by_species_xyz')
    reference = interpolate(wx['field_t_s'],wx['fields_SI'],window)
    report['archived_WarpX168_far_164_total_diagnostic'] = {
        name:field_metrics(interpolate(values['field_t_s'],values['fields_SI'],window),reference)
        for name,values in (('P55EJ',old['PEC']),('P55EK',pec))}
    return report,passed


def controller(ej,eh,benchmark,run_requested):
    import fcntl

    started = perf_counter()
    out = ONLINE_ROOT/f'report_{eh.stamp()}'
    out.mkdir(parents=True)
    artifacts = {}
    scope = dict(status='INPUT_OR_EXECUTION_FAILURE',run_requested=run_requested,launched_new_PEC=False,
                 reused_new_PEC=False,archived_P55EJ_FREE_reused=False,P55EJ_baseline_reruns=0,
                 new_FREE_runs=0,new_WarpX_runs=0,dense_per_step_output_files=0)
    code = 2
    try:
        ec,cfg,_,window,near,old,seals,wx,base = prepare(ej,eh)
        benchmark = (benchmark or latest_benchmark()).resolve()
        gate = authorize(ej,benchmark,base['delivery_SHA256'],cfg['case_id'],base['GPU_uuid'])
        identity = selected_identity(base,gate)
        eh.dump(out/'IDENTITY.json',identity)
        eh.dump(out/'BENCHMARK_AUTHORIZATION.json',dict(microbenchmark=benchmark,sha256=eh.sha(benchmark),gate=gate))
        if os.environ.get('GPU_ID')!='0':
            raise eh.ResourceBlocked('Select the qualified H100 with GPU_ID=0')
        if run_requested:
            key = hashlib.sha256(json.dumps(base,sort_keys=True).encode()).hexdigest()[:20]
            folder = ONLINE_ROOT/f'experiment_{key}'
            folder.mkdir(exist_ok=True)
            with (folder/'LOCK').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                pec,seal = launch(eh,folder,out,identity,benchmark,scope,artifacts)
                ec.validate_reference(pec,cfg['particles_per_species'],779,778,np.asarray(cfg['probes_m']),cfg['dt_s'])
                ec.validate_near(pec,near,cfg['dt_s'])
                scope['PEC_completed'] = True
                report,passed = report_against_ej(ej,cfg,window,near,old,seals,pec,seal,wx)
                scope['archived_P55EJ_FREE_reused'] = True
                eh.dump(out/'D072_ONLINE_WALL_REPORT.json',report)
                scope['status'],code = report['status'],0 if passed else 3
        else:
            scope['status'],code = 'P55EK_ONLINE_AUTHORIZED_ONLY',0
    except BenchmarkGateError as exc:
        scope.update(status='P55EK_ONLINE_BLOCKED_BY_MICROBENCHMARK',error=str(exc))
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
        eh.dump(out/'RUN_SCOPE.json',dict(execution_exit_code=code,report_wall_before_pack_s=perf_counter()-started,
                                         **scope))
        previous_archive = eh.ARCHIVE
        eh.ARCHIVE = ARCHIVE
        try:
            eh.pack(out,artifacts)
        finally:
            eh.ARCHIVE = previous_archive
    print(f'{scope["status"]}\nPYTHON_EXIT_CODE: {code}',flush=True)
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--benchmark-zip',type=Path)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--out',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    ej,eh = dependencies()
    if not args.worker:
        return controller(ej,eh,args.benchmark_zip,args.run)
    try:
        return worker(ej,eh,args.out)
    except BenchmarkGateError as exc:
        print(str(exc),flush=True)
        return 3
    except Exception as exc:
        traceback.print_exc()
        return eh.status(exc)[0]


if __name__=='__main__':
    raise SystemExit(main())
