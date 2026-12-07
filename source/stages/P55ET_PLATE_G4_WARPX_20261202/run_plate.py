"""Run independent G4 and WarpX PEC/FREE pairs for the original P55DK plate."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter
import traceback
from zipfile import ZIP_DEFLATED,ZipFile

import numpy as np

from plate_data import STEPS, WARP_STEPS, compare_plate, digest, load_plate, validate_observations, verify_package


HERE = Path(__file__).resolve().parent
V036 = HERE.parents[1]
ROOT = V036/'V036_P54_25K_ONLINE_PILOT'/'p55et_plate_g4'
EP = HERE.with_name('P55EP_D320_G4_ANCHOR_20261202')
EP_SHA = 'c321fe1d306f0adc2d692fb6d99db2e8dfd40ff05f618c8b69f3c9f3b00cfe84'
CA = HERE.with_name('P55CA_FAIR_H100_20261123')
CA_SHA = '196e2125596b614bbbd3cd3ad9eaa526d326b8ea0f6034ba7509449de45829a1'
DL = HERE.with_name('P55DL_DISTANCE_H100_CLOCK_FIX1_20261125')
DL_SHA = 'a2dd4d56fd3fd8771f4611c8ded5acf453f63059359d50b62c2ba6a35198f529'
EQ = HERE.with_name('P55EQ_D072_WARPX_FREE_20261202')
EQ_SHA = 'fd75e78e9aa196ae37aa79e9700c1f6b6c27529a7d76aa63c7da9a4c88ea3b9e'
ARCHIVE = 'P55ET_PLATE_G4_WARPX_RESULTS.zip'
OBS = 'OBSERVABLES.npz'
ARMS = (('G4','PEC'), ('G4','FREE'), ('WARPX','PEC'), ('WARPX','FREE'))


class QualityError(ValueError):
    pass


class ResourceError(RuntimeError):
    pass


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def read(path):
    return json.loads(path.read_bytes())


def json_encode(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,Path):
        return str(value)
    raise TypeError(f'Cannot write plate report value {type(value).__name__}')


def dump(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=json_encode)+'\n',
                         encoding='utf-8')
    temporary.replace(path)


def identity(cfg, near, meta):
    parents = {p.name:verify_package(p,h) for p,h in ((EP,EP_SHA),(CA,CA_SHA),(DL,DL_SHA),(EQ,EQ_SHA))}
    return dict(case_id=cfg['case_id'],inputs=meta,delivery_sha256=verify_package(HERE),
                installed_parent_manifest_sha256=parents, near_points_m=near.tolist(),
                G4_scheme='V032+NATURAL_HALF_STEP+THREE_AXIS_G4+LIVE_PLATE_YEE+TF4',
                G4_steps=STEPS, WarpX_steps=WARP_STEPS, WarpX_dt_s=cfg['dt_s']/2.)


def numerical_g4(cfg, branch, data, method):
    from plate_geom import FACE_OFFSETS, SHELL_SITES

    continuity = method['continuity']
    pec = branch=='PEC'
    nz = method['nonzero_feedback_boris_steps']
    checks = dict(
        continuity_3112=(continuity['samples']==3112 and continuity['exact_CIC_face_continuity_pass']
                         and continuity['rho_history_roundoff_consistency_pass']
                         and 0. <= continuity['worst_mixed_gate_ratio'] <= 1.),
        source_clock=method['history_last_committed_tick']==3112,
        verified_same_history=method['precheck']['passed'],
        original_geometry_and_source_margin=(method['min_source_margin_norm']>cfg['jefi_source_h_norm']
                                          and 0.<=method['max_particle_speed_over_c']<1.),
        all_actual_CIC=bool(np.all((data['live_CIC_nodes']>0)&(data['live_CIC_nodes']<=8000))),
        nonzero_feedback=(nz>0 if pec else nz==0 and not np.any(data['scattered_SI'])
                          and not np.any(data['near_scattered_SI'])),
        local_surface_counts=(method['local_updates'],method['surface_frames']) == ((1557,778) if pec else (0,0)))
    if pec:
        flux,tf4,half_k = (method[k] for k in ('flux','TF4','half_K'))
        checks.update(closed_flux=flux['pass_flux_gates'] and flux['frames_checked']==778,
                      boundary_zero=method['max_boundary_residual']==0.,
                      original_K=(half_k['even_half_steps']==half_k['odd_half_steps']==778
                                  and half_k['fallback_half_steps']==0),
                      mapped_surface=(tf4['mapped_rows']==FACE_OFFSETS[-1]
                          and tf4['compact_source_points']==SHELL_SITES and tf4['last_finalized_fine_tick']==3108
                          and tf4['published_finalized_frames']==778 and tf4['all_published_rows_verified_zero_interior']
                          and bool(np.all((data['mapper_defects']>=0.)
                                         &(data['mapper_defects']<=64*np.finfo(np.float64).eps)))))
    return dict(passed=all(checks.values()),checks=checks)


def g4_worker(out,cfg,initial,near,gpu,branch):
    started = perf_counter()
    sys.path.insert(1,str(EP))
    import run_g4_d320 as ep

    if Path(ep.__file__).resolve().parent != EP:
        raise ValueError('G4 installation differs from the pinned P55EP')
    ek,eh,*_ = ep.prepare()
    runtime = ek.BASE/'JefiPIC_Benchmark_A_Gate3_A0v004_refinedPEC_v008'/'v023_runtime'
    sys.path[:0] = [str(ek.BASE/'JefiPIC-charge_conservation'),str(runtime),str(runtime/'vendor/local_fdtd')]
    from kit import Monitor,cu_context

    cp = cu_context(out,gpu,eh.STARTUP_GIB)
    if cp.cuda.runtime.getDeviceCount()!=1:
        raise ResourceError('Select exactly one CUDA GPU for the source worker')
    from plate_g4 import run

    monitor = Monitor(cp)
    data,method = run(cfg,initial,near,branch,monitor,checkpoint=lambda x:dump(out/'PREFIX_PARITY.json',x))
    cp.cuda.Stream.null.synchronize()
    quality = numerical_g4(cfg,branch,data,method)
    dump(out/'G4_QUALITY.json',quality)
    if not quality['passed']:
        raise QualityError(f'DK G4 physical audit did not pass: {quality["checks"]}')
    return data,dict(method=method, quality=quality, memory=monitor.report(),worker_wall_s=perf_counter()-started)


def worker(out):
    job = read(out/'JOB.json')
    cfg,initial,_,near,meta = load_plate()
    if (identity(cfg,near,meta)!=job['identity'] or job['GPU']['uuid']!=os.environ.get('CUDA_VISIBLE_DEVICES')
            or job['CPU_cores']!=sorted(os.sched_getaffinity(0))):
        raise ValueError('Worker source, selected GPU or CPU affinity differs from the job')
    engine,branch = (job[k] for k in ('engine','branch'))
    if (engine,branch) not in ARMS:
        raise ValueError('Unknown plate simulation arm')
    if engine == 'G4':
        data,receipt = g4_worker(out,cfg,initial,near,job['GPU'],branch)
    else:
        from plate_warpx import run

        data,receipt = run(cfg,initial,near,branch,out,job['GPU'])
    validate_observations(cfg,near,data,engine)
    if engine == 'G4':
        np.savez_compressed(out/'OBSERVABLES.tmp.npz',**data)
        (out/'OBSERVABLES.tmp.npz').replace(out/OBS)
    dump(out/'WORKER.json',dict(identity=job['identity'],engine=engine,branch=branch, pid=os.getpid(),
         status='P55ET_ARM_COMPLETE',observations_sha256=digest(out/OBS), receipt=receipt, GPU=job['GPU']))
    return 0


def launch(out, engine, gpu, cores, resources):
    from gpu_activity import GPUActivity

    uuid = gpu['uuid']
    pre = resources.check_resources(uuid,out,report_path=out/'ARM_PREFLIGHT.json')
    activity = GPUActivity(uuid) if engine == 'G4' else None
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS=str(len(cores)),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
               NUMBA_NUM_THREADS=str(len(cores)),OMP_PROC_BIND='false',
               NUMBA_CUDA_PER_THREAD_DEFAULT_STREAM='0',CUDA_PYTHON_CUDA_PER_THREAD_DEFAULT_STREAM='0')
    command = [sys.executable,'-B','-u',str(HERE/'run_plate.py'),'--worker',str(out)]
    log = out/'WORKER.log'
    pids,peak,failed = {},None,0
    original = os.sched_getaffinity(0)
    os.sched_setaffinity(0,cores)
    try:
        if activity is not None:
            activity.begin()
        with log.open('x',encoding='utf-8') as sink:
            started = perf_counter()
            proc = subprocess.Popen(command,stdout=sink,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            print(f'P55ET START {out.parent.name} GPU {uuid} PID {proc.pid}\nWorker log: {log}',flush=True)
            next_report = started+30.
            try:
                while proc.poll() is None:
                    if activity is not None:
                        resources.record_activity(pids,activity.poll())
                        apps,error = resources.observed_gpu_processes(uuid)
                        failed += int(error is not None)
                        live = apps.get(proc.pid)
                        if live is not None:
                            peak = max(live,peak or 0)
                    if perf_counter() >= next_report:
                        print(f'P55ET {out.parent.name} elapsed {perf_counter()-started:.1f} s',flush=True)
                        next_report += 30.
                    try:
                        proc.wait(timeout=1.)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                resources.stop_group(proc)
            wall = perf_counter()-started
            if activity is not None:
                resources.record_activity(pids,activity.poll())
                info = resources.classify_activity(activity.report(),pids,proc.pid)
    finally:
        os.sched_setaffinity(0,original)
        if activity is not None:
            activity.close()
    if activity is not None:
        dump(out/'G4_TELEMETRY.json',dict(wall_s=wall,GPU=gpu,sampled_peak_GPU_GiB=peak/1024. if peak else None,
                                         process_query_failures=failed,GPU_activity=info))
    if proc.returncode:
        with log.open('rb') as stream:
            stream.seek(max(0,log.stat().st_size-7500))
            print(stream.read().decode('utf-8','replace'),flush=True)
        error = {3:QualityError,4:ResourceError}.get(proc.returncode, RuntimeError)
        raise error(f'{out.parent.name} worker exit {proc.returncode}. Read {log}')
    seal = read(out/'WORKER.json')
    if seal['pid']!=proc.pid or seal['status']!='P55ET_ARM_COMPLETE' or seal['GPU']['uuid']!=pre['GPU']['uuid']:
        raise ValueError('The completed process differs from the started solver')
    seal['complete_process_wall_s'] = wall
    if activity is not None:
        seal['GPU_telemetry'] = read(out/'G4_TELEMETRY.json')
    return seal


def phase(root, label, engine, branch, ident, gpu, cores, resources, artifacts):
    folder = root/label
    folder.mkdir(exist_ok=True)
    final = folder/'complete'
    if final.is_dir():
        artifacts[label] = final
        return final,read(final/'COMPLETE.json'),True
    attempt = folder/f'attempt_{stamp()}'
    attempt.mkdir()
    artifacts[label] = attempt
    dump(attempt/'JOB.json',dict(identity=ident, engine=engine, branch=branch,GPU=gpu,CPU_cores=cores))
    seal = launch(attempt,engine,gpu,cores,resources)
    dump(attempt/'COMPLETE.json',seal)
    attempt.rename(final)
    artifacts[label] = final
    return final,seal,False


def pack(out,artifacts):
    sources = {p.name:p for p in out.iterdir() if p.is_file() and p.suffix in ('.json','.npz','.log')
               and p.name!='RESULT_CATALOG.json'}
    for label,folder in artifacts.items():
        sources.update({f'{label}/{p.name}':p for p in folder.iterdir() if p.is_file()
                        and p.suffix in ('.json','.npz','.log') and not p.name.endswith('.tmp.npz')})
    dump(out/'RESULT_CATALOG.json',{key:digest(path) for key,path in sources.items()})
    path = out/ARCHIVE
    temp = path.with_suffix('.zip.tmp')
    with ZipFile(temp,'x',ZIP_DEFLATED) as z:
        for key,source in sorted(sources.items()):
            z.write(source,key)
        z.write(out/'RESULT_CATALOG.json','RESULT_CATALOG.json')
    temp.replace(path)
    return path


def controller(requested):
    out = ROOT/f'report_{stamp()}'
    out.mkdir(parents=True)
    scope = dict(run_requested=requested,new_arms=[],reused_arms=[],new_large_per_step_files=0)
    artifacts = {}
    status,code = 'P55ET_INPUT_OR_EXECUTION',2
    try:
        import fcntl

        cfg,_,times,near,meta = load_plate()
        ident = identity(cfg,near,meta)
        dump(out/'IDENTITY.json',ident)
        dump(out/'PLAN.json',dict(case=cfg, near=near, far_window_s=times, original_DK_inputs=meta))
        sys.path[:0] = [str(DL),str(CA)]
        import resources
        from plate_warpx import GPU_SHA256
        from warpx_driver import find_executable

        index = os.environ.get('GPU_ID','')
        if not index.isdecimal():
            raise ResourceError('Set GPU_ID to a physical nvidia-smi index')
        pre = resources.check_resources(index,out,report_path=out/'GPU_PREFLIGHT.json')
        gpu = pre['GPU']
        if 'H100' not in gpu['name']:
            raise ResourceError('Use an H100 to run the registered plate comparison')
        executable,origin = find_executable(V036)
        if digest(executable)!=GPU_SHA256:
            raise ValueError('WarpX binary must match the earlier native CUDA reference')
        dump(out/'WARPX_EXECUTABLE.json',dict(path=executable,origin=origin,sha256=GPU_SHA256))
        cores = sorted(os.sched_getaffinity(0))[:8]
        if len(cores)!=8:
            raise ResourceError('The registered comparison uses 8 CPU threads')
        print(f'P55ET_PREFLIGHT_READY {cfg["case_id"]} {gpu["uuid"]}',flush=True)
        status,code = 'P55ET_PREFLIGHT_READY',0
        if requested:
            root = ROOT/('experiment_'+sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:20])
            root.mkdir(exist_ok=True)
            obs = {'G4':{},'WARPX':{}}
            solver_receipts = {'G4':{},'WARPX':{}}
            with (root/'active.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                for engine,branch in ARMS:
                    name = f'{engine}_{branch}'
                    folder,seal,reused = phase(root,name,engine,branch,ident,gpu,cores,resources,artifacts)
                    if (seal['identity']!=ident or seal['engine']!=engine or seal['branch']!=branch
                            or seal['observations_sha256']!=digest(folder/OBS)):
                        raise ValueError(f'{name} retained a conflicting input or output seal')
                    with np.load(folder/OBS,allow_pickle=False) as arrays:
                        obs[engine][branch] = dict(arrays)
                    solver_receipts[engine][branch] = seal['receipt']
                    scope['reused_arms' if reused else 'new_arms'].append(name)
            report,aligned = compare_plate(cfg,times,near,obs,solver_receipts)
            dump(out/'PLATE_COMPARISON.json',report)
            np.savez_compressed(out/'PLATE_MATCHED_FIELDS_MOMENTUM.npz',**aligned)
            status,code = 'P55ET_MEASURED',0
    except KeyboardInterrupt:
        code,status = 130,'P55ET_INTERRUPTED'
    except BlockingIOError:
        code,status = 5,'P55ET_ACTIVE'
    except Exception as exc:
        code = error_code(exc)
        status = {2:'P55ET_INPUT_OR_EXECUTION',3:'P55ET_NUMERICAL_GATE',4:'P55ET_RESOURCES'}[code]
        scope['error'] = str(exc)
        traceback.print_exc()
    dump(out/'RUN_SCOPE.json',dict(scope,status=status,execution_exit_code=code))
    print(f'{status}\nPYTHON_EXIT_CODE: {code}\nRESULT_ZIP: {pack(out,artifacts)}',flush=True)
    return code


def error_code(exc):
    name = type(exc).__name__
    if isinstance(exc,(ResourceError,MemoryError)) or name in ('ResourceBlocked','OutOfMemoryError','MemoryError'):
        return 4
    if isinstance(exc,QualityError) or name in ('QualityError','NumericalQualityError','SurfaceAuditFailure'):
        return 3
    return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()

    def interrupted(signum,_frame):
        raise KeyboardInterrupt(signum)

    for name in ('SIGTERM','SIGHUP'):
        if hasattr(signal,name):
            signal.signal(getattr(signal,name),interrupted)
    if args.worker is None:
        return controller(args.run)
    try:
        return worker(args.worker)
    except Exception as exc:
        traceback.print_exc()
        return error_code(exc)


if __name__ == '__main__':
    raise SystemExit(main())
