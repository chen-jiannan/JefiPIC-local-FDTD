"""Fill the registered G4/WarpX distance curve while reusing D224/D320/D650 evidence."""

import argparse
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter, time_ns
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from curve_outputs import write_outputs
from distance_evidence import (CLEAN, WARPX_ARENA_BYTES, WARPX_START_GIB, align_warpx,
                               load_evidence, summarize)


HERE=Path(__file__).resolve().parent
V036=HERE.parents[1]
ROOT=V036/'V036_P54_25K_ONLINE_PILOT'/'p55es_distance_curve'
ER=HERE.with_name('P55ER_D650_G4_CROSSOVER_20261202')
EP=HERE.with_name('P55EP_D320_G4_ANCHOR_20261202')
CA=HERE.with_name('P55CA_FAIR_H100_20261123')
DL=HERE.with_name('P55DL_DISTANCE_H100_CLOCK_FIX1_20261125')
PINS={ER:'1fa9fd11787bc686f471f265638fc5545ae3cbdc2b1d45f089762b46cc2a3f4c',
      EP:'c321fe1d306f0adc2d692fb6d99db2e8dfd40ff05f618c8b69f3c9f3b00cfe84',
      CA:'196e2125596b614bbbd3cd3ad9eaa526d326b8ea0f6034ba7509449de45829a1',
      DL:'a2dd4d56fd3fd8771f4611c8ded5acf453f63059359d50b62c2ba6a35198f529'}
ARCHIVE='P55ES_DISTANCE_CURVE_RESULTS.zip'
OBS='OBSERVABLES.npz'


def dependencies():
    sys.path.insert(1,str(ER))
    import run_g4_crossover as er

    if Path(er.__file__).resolve()!=ER/'run_g4_crossover.py':
        raise ValueError('Original P55ER launcher import was shadowed')
    ep=er.load_ep()
    for item,expected in PINS.items():
        er.verify_package(ep,item,expected)
    return er,ep,er.verify_package(ep,HERE)


class Replays:
    def __init__(self, cases, labels):
        from ep_plan import DelayedG4Probe

        self.probes={name:DelayedG4Probe(*cases[name]) for name in labels}
        self.result={}
        self.audit={}

    def evaluate(self, cp, query, owner, surface, scale, guard):
        started=perf_counter()
        by_distance={}
        for name,replay in self.probes.items():
            t0=perf_counter()
            replay.evaluate(cp,query,owner,surface,scale,guard)
            cp.cuda.Stream.null.synchronize()
            by_distance[name]=dict(replay.audit,isolated_complete_replay_wall_s=perf_counter()-t0)
            by_distance[name]['status']=f'{name}_G4_TF4_CAUSAL_COVERAGE_PASS'
            self.result.update({f'{name}_{key}':value for key,value in replay.result.items()})
        self.audit=dict(by_distance=by_distance,measured_all_replays_wall_s=perf_counter()-started,
                        reused_one_778_step_source_advance=True)


def job_identity(base,release,cases,labels):
    return {**base,'case_id':'P55ES:original-D072-source:common-emission',
            'P55ES_release_manifest_sha256':release,'receive_plans':{
                key:{'case':cases[key][0],'times_s':cases[key][1].tolist()} for key in labels}}


def worker_job(ep,out):
    job=ep.read(out/'JOB.json')
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != job['GPU']['uuid']
            or sorted(os.sched_getaffinity(0))!=job['CPU_cores']):
        raise ValueError('P55ES worker does not match the registered physical GPU or CPU affinity')
    return job


def g4_worker(ep,release,out):
    from ep_plan import check_live_source_case

    job=worker_job(ep,out)
    cases,*_=load_evidence()
    labels=job['labels']
    if labels not in (['D224','D625'],['D224','D625','D700']):
        raise ValueError('Unregistered P55ES G4 probe batch')
    original_prepare=ep.prepare

    def prepare():
        ek,eh,cfg,initial,near,_,ref,receipt,base=original_prepare()
        identity=job_identity(base,release,cases,labels)
        for key in labels:
            check_live_source_case(cfg,cases[key][0])
        if identity!=job['identity']:
            raise ValueError('P55ES worker case identity changed')
        cfg={**cfg,'probes_m':cases['D625'][0]['probes_m']}
        return ek,eh,cfg,initial,near,Replays(cases,labels),ref,receipt,identity

    ep.prepare=prepare
    try:
        return ep.worker(out)
    finally:
        ep.prepare=original_prepare


def read_warpx_outputs(out,case):
    """Read every native field row even if the original count gate failed."""
    steps=np.arange(case['steps']+1)
    clock=steps*case['dt_s']
    tables={}
    for name,width in (('number',8),('p0',12),('momentum',20)):
        raw=np.loadtxt(out/'reduced'/f'{name}.txt',skiprows=1,ndmin=2)
        if (raw.shape!=(len(steps),width) or not np.isfinite(raw).all()
                or not np.array_equal(raw[:,0],steps)
                or not np.allclose(raw[:,1],clock,rtol=0.,atol=6e-22)):
            raise ValueError(f'WarpX {name} does not contain every registered native time')
        tables[name]=raw
    number,field,momentum=(tables[k] for k in ('number','p0','momentum'))
    counts=number[:,3:5].astype(np.int64)
    if (not np.array_equal(number[:,3:5],counts) or not np.array_equal(number[:,2],counts.sum(axis=1))
            or not np.allclose(number[:,6:8],counts*case['macro_weight'],rtol=2e-14,atol=0.)
            or not np.allclose(field[:,2:5],case['probes_m'],rtol=0.,atol=2e-14)):
        raise ValueError('WarpX weight/count bookkeeping or probe differs')
    return dict(steps=steps,field_t_s=clock,point_m=np.asarray(case['probes_m']),counts=counts,
                fields_SI=field[:,None,5:11],momentum_kg_m_s=momentum[:,5:11].reshape(-1,2,3))


def warp_worker(ep,release,out):
    from ep_reference import load_reference

    job=worker_job(ep,out)
    cases,*_=load_evidence()
    label=job['label']
    if label not in ('D625','D700') or job['recipe_SHA256'] != release:
        raise ValueError('Unregistered P55ES WarpX workload')
    case,times=cases[label]
    _,_,_,reference=load_reference()
    sys.path[:0]=[str(DL),str(CA)]
    import case_contract as source
    import resources
    import run_warpx as native
    import warpx_driver as wx
    import warpx_perf as audit

    for module,folder in ((source,CA),(resources,CA),(native,CA),(wx,DL),(audit,CA)):
        if Path(module.__file__).resolve().parent!=folder:
            raise ValueError(f'Shadowed native WarpX module {module.__file__}')
    baseline,initial=source.read_case()
    if case!=job['case'] or baseline['particle_sha256']!=case['particle_sha256']:
        raise ValueError('Native WarpX case differs from the P55ES plan')
    exe,origin=wx.find_executable(V036)
    executable_hash=ep.digest(exe)
    if executable_hash!=reference['warpx_executable_sha256']:
        raise ValueError('Native WarpX is a different build from the registered D320 reference')
    uuid=job['GPU']['uuid']
    info=resources.check_resources(uuid,out,report_path=out/'WARPX_START_RESOURCES.json')
    free=float(info['GPU']['free_GiB'])
    minimum=WARPX_START_GIB[int(label[1:])]
    if free<minimum:
        raise resources.ResourceBlocked(f'{label} needs {minimum:g} GiB free by its measured-memory budget; observed {free:.2f} GiB')
    steps,block,grid,h=audit.verify_case(case,initial)
    inputs=out/'inputs'
    native.build_input(inputs,case,initial,0,True,steps)
    raw=inputs.read_bytes()
    pin=b'amr.blocking_factor = 8\n'
    if raw.count(pin)!=1 or b'amrex.the_arena_init_size' in raw:
        raise ValueError('The registered input generator changed blocking or arena keys')
    raw=raw.replace(pin,f'amr.blocking_factor = {block}\n'.encode('ascii'),1)
    raw+=f'amrex.the_arena_init_size = {WARPX_ARENA_BYTES}\n'.encode('ascii')
    inputs.write_bytes(raw)
    input_hash=ep.digest(inputs)
    log,telemetry=wx._run_native(exe,inputs,out,dict(os.environ),uuid,free)
    text=log.read_text(encoding='utf-8',errors='replace')
    if not (telemetry['native_PID_on_selected_GPU'] or telemetry['GPU_activity_check']['solver_activity']):
        raise ValueError(f'{label} lacks GPU process evidence from native WarpX')
    execution=audit.verify_log(text,grid,case['dt_s'],h,steps,True)
    used=out/'warpx_used_inputs'
    audit.verify_used_inputs(used,audit.parse_used_inputs(inputs),steps,grid,block,case)
    if (int(float(audit.parse_used_inputs(used)['amrex.the_arena_init_size'].strip('"')))!=WARPX_ARENA_BYTES
            or ep.digest(inputs)!=input_hash or ep.digest(exe)!=executable_hash):
        raise ValueError('WarpX effective initial arena, input hash or binary is inconsistent')
    arrays=read_warpx_outputs(out,case)
    _,_,count=align_warpx(case,times,arrays)
    np.savez_compressed(out/OBS,**arrays)
    ep.dump(out/'COMPLETE.json',dict(label=label,case=case,executable_sha256=executable_hash,origin=origin,
            initial_arena_bytes=WARPX_ARENA_BYTES, native_arena_summary=[line.strip() for line in text.splitlines()
                if 'The_Arena::Initialize' in line or 'max space allocated' in line or 'max space used' in line],
            input_sha256=input_hash,used_inputs_sha256=ep.digest(used),observations_sha256=ep.digest(out/OBS),
            native=execution,telemetry=telemetry,count_audit=count))
    print(label,'WarpX completed; original strict count gate',count['strict_particle_count_gate'],flush=True)
    return 0


def run_worker(ep,eh,out,arm,gpu,cores):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',
             NUMBA_CUDA_PER_THREAD_DEFAULT_STREAM='0',CUDA_PYTHON_CUDA_PER_THREAD_DEFAULT_STREAM='0',
             OMP_NUM_THREADS=str(len(cores)),NUMBA_NUM_THREADS=str(len(cores)),OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',OMP_PROC_BIND='false')
    command=[sys.executable,'-B','-u',str(Path(__file__).resolve()),arm,str(out)]
    activity=None
    if arm=='--g4-worker':
        path=eh.PARENTS['BW']/'gpu_activity.py'
        spec=importlib.util.spec_from_file_location('p55es_g4_gpu_activity',path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        activity=module.GPUActivity(gpu['uuid'])
        activity.begin()
    log=out/'WORKER.log'
    rows=[]
    memory=[]
    with log.open('x',encoding='utf-8') as stream:
        begin,t0=time_ns()//1000,perf_counter()
        proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
        print(f'{arm} PID {proc.pid} log {log}',flush=True)
        next_report=t0+30.
        try:
            while proc.poll() is None:
                if activity is not None:
                    rows.extend(activity.poll())
                    try:
                        value=ep.process_vram(gpu['uuid'],proc.pid)
                        if value is not None:
                            memory.append(value)
                    except (OSError,ValueError,subprocess.SubprocessError):
                        pass
                if perf_counter()>=next_report:
                    print(f'{arm} elapsed {perf_counter()-t0:.1f} s',flush=True)
                    next_report+=30.
                try:
                    proc.wait(timeout=1.)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15.)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            stop,t1=time_ns()//1000,perf_counter()
            if activity is not None:
                from ef_activity import sampled_activity

                rows.extend(activity.poll())
                telemetry=activity.report()
                activity.close()
                ep.dump(out/'G4_TELEMETRY.json',dict(process_wall_s=t1-t0,
                        sampled_process_peak_GiB=max(memory,default=None),GPU=gpu,own_pid=proc.pid,
                        telemetry=telemetry,overall=sampled_activity(telemetry,rows,proc.pid,[(begin,stop)])))
    if proc.returncode:
        with log.open('rb') as stream:
            stream.seek(max(0,log.stat().st_size-8000))
            print(stream.read().decode('utf-8',errors='replace'),flush=True)
        error={3:ep.QualityError,4:ep.TimingError}.get(proc.returncode,RuntimeError)
        raise error(f'{arm} exited {proc.returncode}; see {log}')


def _load_obs(ep,out,seal):
    path=out/OBS
    if ep.digest(path)!=seal['observations_sha256']:
        raise ValueError(f'Observables hash differs: {path}')
    with np.load(path,allow_pickle=False) as raw:
        return dict(raw)


def matched_row(report,case,times,g4,wave,source,activity,wx,arena):
    tag=case['study_distance']
    if (not np.array_equal(g4[f'{tag}_time_s'],times)
            or not np.array_equal(g4[f'{tag}_point_m'],case['probes_m'])):
        raise ValueError(f'{tag} G4 output point/clock differs from the plan')
    aligned,mask,count=align_warpx(case,times,wave)
    audits=source['method']['delayed_probe']
    one=audits['by_distance'][tag]['isolated_complete_replay_wall_s']
    total=activity['process_wall_s']-audits['measured_all_replays_wall_s']+one
    if one<=0. or total<=source['wall']['source_main_loop_s']:
        raise ValueError('Unexpected shared/per-receiver measured timing boundaries')
    clean=activity['overall']['status']==CLEAN and wx['clean']
    row=summarize(case,g4[f'{tag}_fields_SI'],aligned,mask,count['strict_particle_count_gate']=='PASS',
        total,wx['seconds'],activity['sampled_process_peak_GiB'],wx['gpu'],clean,
        'measured shared process minus all replays plus this isolated replay',arena,count)
    row.update(G4_shared_worker_seconds=activity['process_wall_s'],G4_shared_replays_seconds=audits['measured_all_replays_wall_s'],
               G4_receiver_replay_seconds=one)
    np.savez_compressed(report/f'{tag}_MATCHED_FIELDS.npz',time_s=times,point_m=case['probes_m'],
          G4_total_SI=g4[f'{tag}_fields_SI'],G4_incident_SI=g4[f'{tag}_incident_SI'],
          G4_scattered_SI=g4[f'{tag}_scattered_SI'],WarpX_total_SI=aligned,count_preserving_frames=mask)
    return row


def measurements(ep,eh,report,release,base,reference,plans,labels,rows,pending,scope,w224,archive224,gpu):
    import fcntl

    historical=reference[3]['CPU_cores']
    allowed=sorted(os.sched_getaffinity(0))
    cores=historical if set(historical).issubset(allowed) else allowed[:8]
    if len(cores)!=8:
        raise ep.TimingError('Eight CPU cores are required for the registered timing workload')
    identity=job_identity(base,release,plans,labels)
    original_affinity=os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0,cores)
        with (ROOT/f'active_{gpu["uuid"]}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            dest=report/'G4_SHARED'
            dest.mkdir()
            ep.dump(dest/'JOB.json',dict(labels=labels,GPU=gpu,CPU_cores=cores,identity=identity))
            scope['new_G4_source_attempts']=1
            run_worker(ep,eh,dest,'--g4-worker',gpu,cores)
            seal=ep.read(dest/'WORKER.json')
            activity=ep.read(dest/'G4_TELEMETRY.json')
            if (seal['identity']!=identity or not seal['quality']['passed'] or seal['pid']!=activity['own_pid']
                    or seal['source_steps']!=778 or set(seal['method']['delayed_probe']['by_distance'])!=set(labels)):
                raise ValueError('The completed shared G4 source run differs from its registered job')
            g4=_load_obs(ep,dest,seal)
            scope['new_G4_source_completions']=1
            record=dict(seconds=archive224['WarpX_end_to_end_s'],gpu=archive224['sampled_VRAM_GiB']['WarpX'],
                        clean=archive224['timing_qualified'])
            rows.append(matched_row(report,*plans['D224'],g4,w224,seal,activity,record,'archived original WarpX initial arena'))
            pending.pop('D224')
            for label in labels[1:]:
                wdir=report/(label+'_WARPX')
                wdir.mkdir()
                ep.dump(wdir/'JOB.json',dict(label=label,case=plans[label][0],GPU=gpu,CPU_cores=cores,recipe_SHA256=release))
                scope['new_WarpX_attempts'].append(label)
                try:
                    run_worker(ep,eh,wdir,'--warpx-worker',gpu,cores)
                    w=ep.read(wdir/'COMPLETE.json')
                    if w['case']!=plans[label][0] or w['label']!=label:
                        raise ValueError('The native WarpX completion case differs')
                    telemetry=w['telemetry']
                    record=dict(seconds=telemetry['wall_s'],gpu=telemetry['GPU_solver_sampled_peak_GiB'],
                                clean=telemetry['GPU_activity_check']['timing_gpu_clean'])
                    rows.append(matched_row(report,*plans[label],g4,_load_obs(ep,wdir,w),seal,activity,
                               record,'8 GiB initial WarpX arena; grow on demand'))
                    pending.pop(label)
                    scope['new_WarpX_completions'].append(label)
                except (RuntimeError,ValueError,OSError) as exc:
                    code=ep.error_code(exc)
                    pending[label]=str(exc)
                    print(f'{label} incomplete: {exc}',flush=True)
                    if label=='D625':
                        raise
                    scope['optional_D700_failure_code']=code
    finally:
        os.sched_setaffinity(0,original_affinity)


def _pack(ep,report):
    names={p.relative_to(report).as_posix():p for p in report.rglob('*') if p.is_file()
           and p.suffix in ('.npz','.json','.log','.csv','.svg') and not p.name.endswith('.tmp.npz')}
    catalog=report/'RESULT_CATALOG.json'
    ep.dump(catalog,{k:ep.digest(v) for k,v in names.items()})
    with ZipFile(report/ARCHIVE,'x',ZIP_DEFLATED) as output:
        for name,path in sorted(names.items()):
            output.write(path,name)
        output.write(catalog,catalog.name)
    return report/ARCHIVE


def controller(ep,release,args):
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    report=ROOT/f'report_{stamp}'
    report.mkdir(parents=True)
    rows=[]
    pending={key:'pending' for key in ('D224','D625','D700')}
    scope=dict(run_requested=args.run,archive_only=args.archive_only,new_G4_source_attempts=0,
               new_G4_source_completions=0,new_WarpX_attempts=[],new_WarpX_completions=[],
               G4_archive_points=['D320','D650'],WarpX_archive_points=['D224','D320','D650'])
    status,code='P55ES_INPUT_OR_EXECUTION',2
    try:
        plans,existing,w224,archive224,emission,dm_gpu=load_evidence()
        rows.extend(existing)
        ep.dump(report/'DISTANCE_PLAN.json',dict(common_emission_window_s=emission,registered_anchor_GPU=dm_gpu,
                 source_steps=778,passive_receivers_per_task=1,new_warpx_start_budget_GiB=WARPX_START_GIB,
                 new_warpx_initial_arena_bytes=WARPX_ARENA_BYTES,
                 cases={key:dict(case=case,times_s=times) for key,(case,times) in plans.items()}))
        if args.archive_only:
            status,code='P55ES_ARCHIVE_TABLE_COMPLETE',0
        else:
            _,eh,_,_,_,_,reference,_,base=ep.prepare()
            gpu=eh.get_gpu(report)
            if gpu['name']!=dm_gpu or gpu['free_GiB']<WARPX_START_GIB[625]:
                raise ep.TimingError(f'D625 needs a {dm_gpu} and at least {WARPX_START_GIB[625]:g} GiB free by its allocation model')
            labels=['D224','D625']
            if not args.no_d700 and gpu['free_GiB']>=WARPX_START_GIB[700]:
                labels.append('D700')
            else:
                pending['D700']='disabled' if args.no_d700 else 'below D700 60 GiB startup budget'
            ep.dump(report/'DISTANCE_PREFLIGHT_SELECTION.json',dict(labels=labels,GPU=gpu,D700_disposition=pending['D700']))
            status,code='P55ES_PREFLIGHT_READY',0
            print(status,labels,flush=True)
            if args.run:
                measurements(ep,eh,report,release,base,reference,plans,labels,rows,pending,scope,w224,archive224,gpu)
                status='P55ES_DISTANCE_MEASUREMENTS_COMPLETE'
    except BlockingIOError:
        status,code='P55ES_ACTIVE',5
    except KeyboardInterrupt:
        status,code='P55ES_INTERRUPTED',130
    except Exception as exc:
        code=ep.error_code(exc)
        status={2:'P55ES_INPUT_OR_EXECUTION',3:'P55ES_NUMERICAL',4:'P55ES_RESOURCES'}[code]
        scope['error']=str(exc)
        traceback.print_exc()
    finally:
        scope.update(status=status,execution_exit_code=code)
        ep.dump(report/'RUN_SCOPE.json',scope)
        if rows:
            summary=write_outputs(report,rows,pending)
            ep.dump(report/'DISTANCE_EFFICIENCY.json',summary)
        print(f'{status}\nPYTHON_EXIT_CODE: {code}\nRESULT_ZIP: {_pack(ep,report)}',flush=True)
    return code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--archive-only',action='store_true')
    mode.add_argument('--g4-worker',type=Path,help=argparse.SUPPRESS)
    mode.add_argument('--warpx-worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--no-d700',action='store_true')
    args=parser.parse_args()
    _,ep,release=dependencies()

    def interrupted(signum,_frame):
        raise KeyboardInterrupt(signum)

    for signum in (getattr(signal,'SIGTERM',None),getattr(signal,'SIGHUP',None)):
        if signum is not None:
            signal.signal(signum,interrupted)
    if args.g4_worker or args.warpx_worker:
        try:
            return g4_worker(ep,release,args.g4_worker) if args.g4_worker else warp_worker(ep,release,args.warpx_worker)
        except KeyboardInterrupt:
            return 130
        except Exception as exc:
            traceback.print_exc()
            return ep.error_code(exc)
    return controller(ep,release,args)


if __name__=='__main__':
    raise SystemExit(main())
