"""Preflight, run or reuse the two sequential phases, and pack light evidence."""
import argparse
import datetime as dt
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

from ea_case import HERE, OUT, CASE_ID, RESULT_ZIP, experiment_key, references, verify_inputs
from kit import (EvidenceError, QualityError, ResourceError, Monitor, cu_context, dump, gpu_resources,
                 phase_memory, read, sha, verify)

PHASE_FILES = {
    'LOCAL':('INCIDENT.npz','CENTRAL_SURFACE.npz','SURFACE_HISTORY.json','LOCAL_AND_SOURCE_QUALITY.json',
             'GEOMETRY_AND_CLOUD.json','QUERY_CONTROL.json','GPU_RUNTIME.json','PHASE_SCOPE.json','ALL625_SOURCE_AUDIT.jsonl',
             'PRE_LOCAL_COMPARISON.json','SOURCE_QUALITY.json','ACTUAL_QUERY_CONTROL.json',
             'A_ENDPOINT_COMPATIBILITY.json','DIRECT_CAUSAL_COVERAGE.json','SIX_FACE_OPERATOR_CONTROL.json'),
    'SCATTER':('SCATTERED.npz','SCATTER_CONTROL.json','SCATTER_QUALITY.json','ACTUAL_IMPORTS.json','GPU_RUNTIME.json','PHASE_SCOPE.json'),
}


def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def code(exc):
    if isinstance(exc,(ResourceError,MemoryError)) or type(exc).__name__ in ('ResourceBlocked','OutOfMemoryError'):
        return 4
    if isinstance(exc, EvidenceError) or type(exc).__name__=='ExistingEvidence':
        return 5
    if isinstance(exc, QualityError) or type(exc).__name__=='QualityFailure':
        return 3
    return 2


def worker(phase, dest, local, expected_gpu, key):
    import resource

    started=time.monotonic()
    guard=None
    rc=2
    scope={'case_id':CASE_ID,'phase':phase,'phase_numerical_started':False}
    try:
        ay, bd, locked = verify_inputs()
        refs=references()
        if experiment_key(refs[-1])!=key:
            raise EvidenceError('Reference evidence changed since controller verification')
        required=phase_memory(ay,bd)[phase]
        gpu=gpu_resources(dest,required)
        if gpu['uuid']!=expected_gpu:
            raise EvidenceError('GPU UUID changed after controller preflight')
        cp=cu_context(dest,gpu,required)
        guard=Monitor(cp)
        scope['phase_numerical_started']=True
        if phase=='LOCAL':
            from ea_local import run

            run(cp,ay,locked,refs,dest,guard)
        else:
            from scatter_branch import run

            run(cp,bd,refs,local,dest,gpu,guard)
        rc=0
    except Exception as exc:
        rc=code(exc)
        scope['error']=repr(exc)
        traceback.print_exc()
    finally:
        scope.update(exit_code=rc, wall_s=time.monotonic()-started,
                     host_RSS_peak_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
        if guard is not None:
            scope.update(guard.report())
        dump(dest/'PHASE_SCOPE.json',scope)
    if rc==0:
        dump(dest/'COMPLETE.json',{'identity':key,'phase':phase,
                                  'files':{n:sha(dest/n) for n in PHASE_FILES[phase]}})
    return rc


def sealed(path, phase, key):
    record=read(path/'COMPLETE.json')
    if record['identity']!=key or record['phase']!=phase or set(record['files'])!=set(PHASE_FILES[phase]):
        raise EvidenceError(f'Sealed stage identity or catalog differs: {path}')
    for n,h in record['files'].items():
        verify(path/n,h)
    return path


def cached(experiment, phase, key):
    complete=sorted((experiment/phase).glob('attempt_*/COMPLETE.json'))
    if not complete:
        return None
    if len(complete)>1:
        raise EvidenceError(f'More than one completed attempt under {experiment/phase}')
    return sealed(complete[0].parent,phase,key)


def launch(experiment, phase, local, gpu, key, scope, lock):
    existing=cached(experiment,phase,key)
    if existing is not None:
        scope['reused_stages'].append(phase)
        print('REUSED_SEALED',phase,existing,flush=True)
        return existing
    stage=experiment/phase/('attempt_'+stamp())
    stage.mkdir(parents=True)
    scope['attempts'][phase]=str(stage)
    log=stage/'WORKER.log'
    print('START',phase,gpu['uuid'],'log',log,flush=True)
    command=[sys.executable,'-B','-u',str(HERE/'run_b2_all_face.py'),'--worker',phase,
             str(stage),str(local or stage),gpu['uuid'],key]
    with log.open('w',encoding='utf-8') as stream:
        proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print('RUNNING',phase,'log',log,flush=True)
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
    if proc.returncode:
        print('\n'.join(log.read_text(encoding='utf-8',errors='replace').splitlines()[-30:]),flush=True)
        error={3:QualityError,4:ResourceError,5:EvidenceError}.get(proc.returncode,RuntimeError)
        raise error(f'{phase} worker exited {proc.returncode}. Read {log}')
    return sealed(stage,phase,key)


def pack(report, stages):
    destination=report/RESULT_ZIP
    tmp=destination.with_suffix('.tmp')
    contents={p.name:p for p in report.iterdir() if p.is_file() and p.suffix!='.tmp'}
    for phase, path in stages.items():
        for p in path.iterdir():
            if p.is_file() and p.suffix in ('.npz','.json','.jsonl','.log'):
                contents[f'{phase}/{p.name}']=p
    dump(report/'RESULT_CATALOG.json',{n:sha(p) for n,p in contents.items()})
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as output:
        for n,path in contents.items():
            output.write(path,'results/'+n)
        output.write(report/'RESULT_CATALOG.json','results/RESULT_CATALOG.json')
        for n in ['MANIFEST.json',*read(HERE/'MANIFEST.json')['files']]:
            output.write(HERE/n,'package/'+n)
    tmp.replace(destination)
    print('RESULT_ZIP:',destination,flush=True)


def controller(run):
    import fcntl
    from ea_report import compare

    begin=time.monotonic()
    report=OUT/('report_'+stamp())
    report.mkdir(parents=True)
    status={'case_id':CASE_ID,'run_requested':run,'measurement_completed':False,
            'reused_stages':[],'attempts':{},'new_LW_queries':0,'new_WarpX_steps':0,'new_Boris_steps':0,'new_full_A_runs':0,'new_C_runs':0}
    stages={}
    rc=2
    try:
        ay,bd,locked=verify_inputs()
        refs=references()
        dump(report/'INPUT_HASHES.json',{'frozen_sources':locked,'reference_files':refs[-1],
                                         'delivery_SHA256':sha(HERE/'MANIFEST.json')})
        key=experiment_key(refs[-1])
        experiment=OUT/'experiments'/key[:20]
        experiment.mkdir(parents=True,exist_ok=True)
        with (experiment/'LOCK').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise EvidenceError('An identical experiment is active') from exc
            for phase in PHASE_FILES:
                old=cached(experiment,phase,key)
                if old is not None:
                    stages[phase]=old
            if 'SCATTER' in stages and 'LOCAL' not in stages:
                raise EvidenceError('Scatter stage has no corresponding completed local history')
            plan=phase_memory(ay,bd)
            pending=[phase for phase in PHASE_FILES if phase not in stages]
            dump(report/'PLAN.json',{'new_B2_open_loop_branches':1,
                 'sequential_GPU_min_start_GiB':plan,'pending_stages':pending,
                 'source_native_rows':625,'local_advances':218,'surface_rows':217,'six_face_rows':169510,
                 'original_27_points_frames':91,'aligned_groups_offsets':[0,8,17],
                 'existing_scatter_LW_aligned_frame_counts':[91,91,91],
                 'requires_DZ_direct_and_six_face_query_controls_before_local':True,
                 'reused_DY_and_DZ_archives':True,'new_full_A_runs':0,'new_C_runs':0})
            gpu=gpu_resources(report,max(plan[phase] for phase in pending)) if pending else None
            print('P55EA_PREFLIGHT_READY',gpu['uuid'] if gpu else 'ALL_STAGES_SEALED',flush=True)
            rc=0
            if run:
                stages['LOCAL']=launch(experiment,'LOCAL',None,gpu,key,status,lock)
                stages['SCATTER']=launch(experiment,'SCATTER',stages['LOCAL'],gpu,key,status,lock)
                rc=compare(report,stages['LOCAL'],stages['SCATTER'],refs)
                status['measurement_completed']=True
    except KeyboardInterrupt:
        rc=130
        status['error']='Interrupted at the foreground terminal'
    except Exception as exc:
        rc=code(exc)
        status['error']=repr(exc)
        (report/'FAILURE.log').write_text(traceback.format_exc(),encoding='utf-8')
        traceback.print_exc()
    finally:
        for phase,path in status['attempts'].items():
            stages.setdefault(phase,Path(path))
        dump(report/'RUN_SCOPE.json',{**status,'exit_code':rc,'wall_s':time.monotonic()-begin})
        pack(report,stages)
    return rc


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--worker',nargs=5,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        phase,dest,local,gpu,key=args.worker
        return worker(phase,Path(dest),Path(local),gpu,key)
    return controller(args.run)


if __name__=='__main__':
    sys.exit(main())
