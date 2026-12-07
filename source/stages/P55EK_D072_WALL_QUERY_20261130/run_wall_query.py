"""Benchmark equivalent D072 PEC wall queries at the original even and odd clocks."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from time import perf_counter, time_ns
import traceback
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
EJ = HERE.with_name('P55EJ_D072_STABLE_KNOTS_20261130')
ARCHIVE = 'P55EK_D072_WALL_QUERY_RESULTS.zip'
STEPS = (64, 256, 599)
ARMS = ('BASELINE', 'STABLE', 'TANGENT')
HALVES = ('odd', 'even')
REPEATS = 3
MIN_REDUCTION = .05
CLEAN = 'NO_FOREIGN_GPU_ACTIVITY_SAMPLED'


def install_paths():
    sys.path.insert(1,str(EJ))
    import run_stable_knots as ej

    ej.install_paths()
    import run_profile as ef

    # The frozen EC stack uses DG Fix2's GpuSurface with DS's yee_sigma.
    sys.path.insert(1,str(ef.PARENTS['DG']))
    if Path(ej.__file__).resolve() != EJ/'run_stable_knots.py':
        raise RuntimeError(f'Unexpected original P55EJ driver: {ej.__file__}')


def prepare():
    import kit
    import run_stable_knots as ej

    kit.verify_package(HERE)
    pins = kit.read(HERE/'PARENTS.json')
    kit.verify_package(EJ,pins['EJ_manifest_SHA256'])
    ctx,archive,units,_ = ej.prepare()
    return ctx,archive,units,pins


def side_parity(arm, half, actual, reference, demand):
    from run_profile import parity

    if arm!='TANGENT' or half=='even':
        return parity(actual,reference)
    names = ('Ex','Ey','Ez')
    results = {}
    for col,name in enumerate(names):
        mask = demand.required_E[:,col]
        if np.any(mask):
            results[name] = parity(actual[mask,col,None],reference[mask,col,None])
    return dict(passed=bool(results) and all(x['passed'] for x in results.values()), required_E=results)


def pair_sample(evaluate, arm, guard):
    guard()
    start_us = time_ns()//1000
    started = perf_counter()
    fields,receipts = {},{}
    for half in HALVES:
        before = perf_counter()
        fields[half],info = evaluate(arm,half)
        receipts[half] = dict(info,query_wall_s=perf_counter()-before)
    return fields,dict(method=arm,query_wall_s=perf_counter()-started,start_us=start_us,
                       stop_us=time_ns()//1000,halves=receipts)


def proof_fields(arm, fields, reference, demand):
    return {h:side_parity(arm,h,fields[h],reference[h],demand) for h in HALVES}


def wall_stress(cp, history, evaluate, ready, demand, reference, methods, guard):
    """Amplify history that is committed for even but prohibited for odd."""
    region = slice(ready-1,ready+1)
    held = tuple(data[region].copy() for data in history)
    counts = [int(cp.count_nonzero(values).item()) for values in held]
    audit = {}
    try:
        for data,values in zip(history,held):
            data[region] = values*1024.
        for arm in methods:
            guard()
            actual,_ = evaluate(arm,'odd')
            audit[arm] = side_parity(arm,'odd',actual,reference[arm],demand)
    finally:
        for data,values in zip(history,held):
            data[region] = values
        cp.cuda.Stream.null.synchronize()
    return dict(excluded_rows=[ready-1,ready],nonzero_values_rho_Jx_Jy_Jz=counts,multiplier=1024.,
                excluded_J_is_nonzero=any(counts[1:]), arms=audit)


def compare_anchor(cp, anchor, evaluate, reference, history, demand, extractor, guard, stopped):
    from ek_wall import boundary_parity
    from kit import QualityError

    from numba.core.errors import TypingError

    def qualify(arm, fields, row, *, verify_boundary):
        row['field_parity'] = proof_fields(arm,fields,reference,demand)
        row['required_parity_passed'] = all(p['passed'] for p in row['field_parity'].values())
        if verify_boundary:
            row['boundary_parity'] = {h:boundary_parity(extractor,reference[h],fields[h]) for h in HALVES}
        if not row['required_parity_passed'] or not all(p['passed'] for p in row.get('boundary_parity',{}).values()):
            raise QualityError(f'{arm} failed at wall anchor {anchor["coarse_step"]}')

    def stop_or_raise(arm, exc):
        if arm!='TANGENT':
            raise exc
        stopped[arm] = repr(exc)
        anchor.setdefault('failed_variants',{})[arm] = repr(exc)
        print(f'P55EK TANGENT STOPPED: {exc}',flush=True)

    # Warm each arm outside steady timings and compare the actual Yee writes.
    warm, odd_reference = {},{}
    anchor['warmup'],anchor['pair_trials'] = warm,[]
    for arm in ARMS:
        if arm in stopped:
            continue
        try:
            fields,row = pair_sample(evaluate,arm,guard)
            warm[arm] = row
            qualify(arm,fields,row,verify_boundary=True)
            odd_reference[arm] = fields['odd']
        except (QualityError,TypingError) as exc:
            stop_or_raise(arm,exc)

    for half in HALVES:
        old,new = (warm[a]['halves'][half] for a in ('BASELINE','STABLE'))
        if (not np.array_equal(old['tile_counts'],new['tile_counts']) or
                np.any(np.asarray(new['fallback_pairs_Jx_Jy_Jz'])>old['fallback_pairs_Jx_Jy_Jz'])):
            raise QualityError(f'Stable table changed original wall screening or increased fallback at {half}')
    if 'TANGENT' in odd_reference:
        for half in HALVES:
            base,new = (warm[a]['halves'][half] for a in ('STABLE','TANGENT'))
            base_tiles,new_tiles = map(np.asarray,(base['tile_counts'],new['tile_counts']))
            base_fallback,new_fallback = map(np.asarray,(base['fallback_pairs_Jx_Jy_Jz'],new['fallback_pairs_Jx_Jy_Jz']))
            invalid = (not np.array_equal(base_tiles,new_tiles) or not np.array_equal(base_fallback,new_fallback)
                       if half=='even' else np.any(new_tiles>base_tiles) or np.any(new_fallback>base_fallback))
            if invalid:
                stop_or_raise('TANGENT',QualityError(f'Invalid demanded work coverage at {half}'))
                odd_reference.pop('TANGENT')
                break

    stress = anchor['odd_causal_stress'] = wall_stress(cp,history,evaluate,anchor['ready_tick'],demand,
                                                         odd_reference,tuple(odd_reference),guard)
    if not stress['excluded_J_is_nonzero']:
        raise QualityError('Odd-causal stress did not contain actual excluded nonzero face current')
    for arm,verdict in stress['arms'].items():
        if not verdict['passed']:
            stop_or_raise(arm,QualityError(f'{arm} changed when odd-excluded history was amplified'))

    for repeat in range(REPEATS):
        i = (repeat+STEPS.index(anchor['coarse_step']))%len(ARMS)
        for arm in ARMS[i:]+ARMS[:i]:
            if arm in stopped:
                continue
            try:
                fields,row = pair_sample(evaluate,arm,guard)
                row['round'] = repeat+1
                anchor['pair_trials'].append(row)
                qualify(arm,fields,row,verify_boundary=False)
                for half in HALVES:
                    old = warm[arm]['halves'][half]
                    current = row['halves'][half]
                    if (not np.array_equal(old['tile_counts'],current['tile_counts']) or
                            not np.array_equal(old['fallback_pairs_Jx_Jy_Jz'],current['fallback_pairs_Jx_Jy_Jz'])):
                        raise QualityError(f'{arm} {half} selected work or fallback changed between repeats')
                print(f'P55EK wall {anchor["coarse_step"]} {arm} {repeat+1}/{REPEATS}: '
                      f'{row["query_wall_s"]:.6f}s',flush=True)
            except (QualityError,TypingError) as exc:
                stop_or_raise(arm,exc)
    anchor['completed_variants'] = [arm for arm in ARMS if arm not in stopped]


def measure(out, pre, ctx, archive, units):
    import kit
    from case_contract import read_case
    from eb_gpu import replay_source
    from run_d072_replay import check_same_input
    from run_profile import STARTUP_GIB, parity

    gpu = pre['resources']['GPU']
    cp = kit.cu_context(out,gpu,STARTUP_GIB)
    guard = kit.Monitor(cp)
    start = perf_counter()
    _,_,_,_,_,solver,grid,_,history = replay_source(ctx,out,guard)
    cp.cuda.Stream.null.synchronize()
    report = dict(status='IN_PROGRESS',case_id=ctx['cfg']['case_id'],GPU=gpu,coarse_steps=STEPS,
                  source_replay_wall_s=perf_counter()-start,repeats=REPEATS,anchors=[],stopped_variants={},
                  comparison_scope='Only the two wall calls per coarse step. TANGENT consumes odd boundary E and fully evaluates the even six fields.')
    try:
        from ec_incident import OnlineIncident, identify_patch
        from ek_tangent import BoundaryDemand, query_tangent
        from ek_wall import make_wall_geometry, make_wall_tables, query_full

        cfg = ctx['cfg']
        left = np.asarray(grid['left_boundary'])
        point = np.asarray(read_case()[0]['probes_m'][2])/cfg['length_scale_m']
        p3 = identify_patch(point,grid['shape'],left,grid['spacing'][0],solver.dt)
        if p3 is None or p3[0]!=5323:
            raise kit.EvidenceError('D072 passive probe geometry changed')
        proxy = SimpleNamespace(base=solver.base,Jx_face_GPU=history[1],Jy_face_GPU=history[2],
                                Jz_face_GPU=history[3],last_tick=-1)
        live = OnlineIncident(cp,proxy,grid,solver.dt,cfg['steps'],p3)
        geom = make_wall_geometry(cp,cfg)
        xyz = geom['xyz']
        np.testing.assert_array_equal(xyz,archive['wall_normalized'])
        np.testing.assert_array_equal(geom['offsets'],archive['wall_face_offsets'])
        device_points = cp.asarray(xyz)
        start_demand = perf_counter()
        demand = BoundaryDemand(cp,geom['extractor'])
        report['geometry_report'] = geom['geometry_report']
        report['boundary_demand'] = demand.report()
        report['boundary_plan_sha256'] = demand.sha256
        start_us = time_ns()//1000
        start_build = perf_counter()
        tables = make_wall_tables(cp,live,cfg,xyz,guard)
        cp.cuda.Stream.null.synchronize()
        report['wall_tables'] = dict(details=tables['report'],start_us=start_us,stop_us=time_ns()//1000,
                                     wall_s=perf_counter()-start_build)
        demand_build_wall_s = start_build-start_demand
        before_bind = perf_counter()
        demand.bind(device_points,tables['index'].wall_lattice)
        cp.cuda.Stream.null.synchronize()
        report['boundary_demand_timing'] = dict(plan_wall_s=demand_build_wall_s,
                                                register_rows_wall_s=perf_counter()-before_bind)
        kit.dump(out/'QUERY_TIMING.json',report)

        for step in STEPS:
            guard()
            ready = cfg['timefactor']*step
            proxy.last_tick = ready
            live.update(ready)
            anchor = dict(coarse_step=step,ready_tick=ready,observation_count=len(xyz),
                          clocks={'odd':dict(query_tick=ready-2,available_tick=ready-2),
                                  'even':dict(query_tick=ready,available_tick=ready)})
            report['anchors'].append(anchor)
            reference = {half:live.query.evaluate(device_points,clock['query_tick'],clock['available_tick'],guard)[0]
                         for half,clock in anchor['clocks'].items()}
            anchor['even_frozen_G4_vs_archive'] = parity(reference['even'],archive[f'PEC_FACE_G4_{step}_SI']/units)
            if not anchor['even_frozen_G4_vs_archive']['passed']:
                raise kit.QualityError(f'Original six-face waveforms disagree with P55EF at step {step}')

            def evaluate(arm,half):
                clock = anchor['clocks'][half]
                tick,available = clock['query_tick'],clock['available_tick']
                if arm=='TANGENT' and half=='odd':
                    guard()
                    cp.cuda.Stream.null.synchronize()
                    field,counts,fallback = query_tangent(live.query,tables['index'],tables['stable'],device_points,
                        tables['index'].wall_lattice,tick,available,guard,demand,folded=tables['stable_folded'])
                    cp.asarray(field)
                    cp.cuda.Stream.null.synchronize()
                    return field,dict(tile_counts=counts,fallback_pairs_Jx_Jy_Jz=fallback,field_scope='Yee-required odd E')
                key = 'old' if arm=='BASELINE' else 'stable'
                return query_full(live,tables['index'],tables[key],tables[key+'_folded'],device_points,
                                  tick,available,guard)

            compare_anchor(cp,anchor,evaluate,reference,history,demand,geom['extractor'],guard,report['stopped_variants'])
            kit.dump(out/'QUERY_TIMING.json',report)
        check_same_input(ctx)
        report['status'] = 'P55EK_WALL_MEASUREMENTS_COMPLETE'
        return 0
    except Exception as exc:
        report.update(status='STOPPED',error=repr(exc))
        raise
    finally:
        report['sampled_memory'] = guard.report()
        kit.dump(out/'QUERY_TIMING.json',report)


def paired_trials(anchor, candidate, baseline='BASELINE'):
    pairs = []
    for repeat in range(1,REPEATS+1):
        rows = [r for r in anchor['pair_trials'] if r['round']==repeat and r['method'] in (baseline,candidate)]
        if (len(rows)==2 and {r['method'] for r in rows}=={baseline,candidate} and all(
                r.get('required_parity_passed') and r.get('GPU_activity',{}).get('status')==CLEAN for r in rows)):
            pairs.append({r['method']:r['query_wall_s'] for r in rows})
    return pairs


def summarize(out,pre):
    import kit

    path = out/'QUERY_TIMING.json'
    source = out/'SOURCE_AND_CAUSAL_AUDIT.json'
    report = kit.read(path)
    results = {}
    for arm in ARMS[1:]:
        if arm in report['stopped_variants'] or not all(arm in a['completed_variants'] for a in report['anchors']):
            results[arm] = dict(eligible=False,status='VARIANT_FAILED_OR_INCOMPLETE')
            continue
        paired = {str(a['coarse_step']):paired_trials(a,arm) for a in report['anchors']}
        counts = {step:len(rows) for step,rows in paired.items()}
        if set(paired)!={str(s) for s in STEPS} or not all(n>=2 for n in counts.values()):
            results[arm] = dict(eligible=False,status='INSUFFICIENT_QUALIFIED_PAIRED_REPEATS',clean_pairs_by_step=counts)
            continue
        medians = {step:{name:float(np.median([r[name] for r in rows])) for name in ('BASELINE',arm)}
                   for step,rows in paired.items()}
        costs = {name:sum(row[name] for row in medians.values()) for name in ('BASELINE',arm)}
        reductions = {step:1.-v[arm]/v['BASELINE'] for step,v in medians.items()}
        majority = {step:sum(r[arm]<r['BASELINE'] for r in rows)>len(rows)/2 for step,rows in paired.items()}
        reduction = 1.-costs[arm]/costs['BASELINE']
        results[arm] = dict(eligible=(reduction>MIN_REDUCTION and sum(majority.values())>=2),
                            clean_pairs_by_step=counts, median_improvements_by_step=reductions,
                            majority_wins_by_step=majority, anchor_median_pair_sum_s=costs,
                            aggregate_query_reduction_fraction=reduction)
    eligible = [a for a,r in results.items() if r['eligible']]
    winner = max(eligible,key=lambda a:results[a]['aggregate_query_reduction_fraction']) if eligible else None
    independent = {}
    if 'TANGENT' not in report['stopped_variants']:
        for anchor in report['anchors']:
            step = str(anchor['coarse_step'])
            pairs = paired_trials(anchor,'TANGENT','STABLE')
            if pairs:
                costs = {arm:float(np.median([row[arm] for row in pairs])) for arm in ('STABLE','TANGENT')}
                independent[step] = dict(clean_pairs=len(pairs),pair_wall_median_s=costs,
                                         reduction_fraction=1.-costs['TANGENT']/costs['STABLE'])
    report['selection'] = dict(candidates=results,winner=winner,efficiency_minimum_fraction=MIN_REDUCTION,
                               tangent_only_increment_on_stable_table=independent)
    kit.dump(path,report)
    qualified = winner is not None and report['status']=='P55EK_WALL_MEASUREMENTS_COMPLETE'
    status = 'P55EK_READY_FOR_PEC' if qualified else 'P55EK_STABLE_SPEED_BENEFIT_NOT_ESTABLISHED'
    selected = results[winner] if qualified else {}
    gate = dict(schema_version=1,status=status,online_authorized=qualified,candidate=winner,coarse_steps=list(STEPS),
                GPU=pre['resources']['GPU'],delivery_manifest_SHA256=kit.sha(HERE/'MANIFEST.json'),
                query_timing_SHA256=kit.sha(path),source_audit_SHA256=kit.sha(source),case_id=report['case_id'],
                boundary_plan_sha256=report['boundary_plan_sha256'],all_pointwise_parity=qualified,
                all_boundary_parity=qualified,all_causal=qualified,
                clean_pairs_by_step=selected.get('clean_pairs_by_step',{}),
                aggregate_query_reduction_fraction=selected.get('aggregate_query_reduction_fraction'))
    kit.dump(out/'EK_BENCHMARK_GATE.json',gate)
    print(status,winner or '',flush=True)


def controller(run):
    import fcntl
    import kit
    import run_profile as ef
    from ef_activity import run_monitored
    from run_incident import resources

    started = perf_counter()
    root = kit.RESULTS/'p55ek_d072_wall_query'
    out = root/('report_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True)
    code = 2
    scope = dict(run_requested=run,new_particle_pushes=0,new_local_fdtd_steps=0,new_WarpX_runs=0,
                 new_LW_solves=0,new_scatter_queries=0,scope='PEC wall-only same-history paired microbenchmark')
    try:
        ctx,_,_,pins = prepare()
        res = resources(out,True)
        gpu = res['GPU']
        pre = dict(resources=res,source_hashes=ctx['hashes'],P55EB_identity=ctx['key'],provenance=pins,
                   minimum_GPU_free_GiB=ef.STARTUP_GIB,runtime_reserve_GiB=8.)
        kit.dump(out/'PREFLIGHT.json',pre)
        if gpu['uuid']!=pins['GPU0_UUID'] or str(gpu['index'])!='0':
            raise kit.ResourceError('P55EK paired performance test uses the registered H100 GPU0')
        if gpu['free_GiB']<ef.STARTUP_GIB:
            raise kit.ResourceError('Selected GPU has less than 32 GiB available')
        print('P55EK_PREFLIGHT_READY',gpu['uuid'],flush=True)
        if run:
            with (root/'GPU_0.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                cmd = [sys.executable,'-B','-u',str(HERE/'run_wall_query.py'),'--worker',str(out)]
                code = run_monitored(cmd,gpu,out,ef.PARENTS['BW']/'gpu_activity.py',kit)
                if code==0:
                    summarize(out,pre)
                elif (out/'WORKER.log').is_file():
                    print('\n'.join((out/'WORKER.log').read_text(encoding='utf-8',errors='replace').splitlines()[-40:]),flush=True)
        else:
            code = 0
    except KeyboardInterrupt:
        code,scope['error'] = 130,'Foreground interrupted'
    except Exception as exc:
        code,scope['error'] = ef.status(exc),repr(exc)
        traceback.print_exc()
    finally:
        kit.dump(out/'RUN_SCOPE.json',dict(exit_code=code,wall_s=perf_counter()-started,**scope))
        paths = {p.name:p for p in out.iterdir() if p.is_file() and p.suffix in ('.json','.log','.npz')}
        kit.dump(out/'RESULT_CATALOG.json',{name:kit.sha(path) for name,path in paths.items()})
        tmp = out/(ARCHIVE+'.tmp')
        with ZipFile(tmp,'w',ZIP_DEFLATED) as bundle:
            for name,path in paths.items():
                bundle.write(path,name)
            bundle.write(out/'RESULT_CATALOG.json','RESULT_CATALOG.json')
        tmp.replace(out/ARCHIVE)
        print('RESULT_ZIP:',out/ARCHIVE,flush=True)
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    install_paths()
    if args.worker is None:
        return controller(args.run)
    import kit
    import run_profile as ef

    try:
        ctx,archive,units,_ = prepare()
        pre = kit.read(args.worker/'PREFLIGHT.json')
        if pre['P55EB_identity']!=ctx['key'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=pre['resources']['GPU']['uuid']:
            raise kit.EvidenceError('Worker case or GPU differs from preflight')
        return measure(args.worker,pre,ctx,archive,units)
    except Exception as exc:
        traceback.print_exc()
        return ef.status(exc)


if __name__=='__main__':
    raise SystemExit(main())
