"""Preflight, measure once, seal the raw A waveforms and report."""

import argparse
import datetime as dt
import hashlib
import sys
import time
import traceback
import zipfile
from pathlib import Path

from dz_case import CASE, CHECK_FRAMES, HERE, OUT, verify_inputs
import kit


RESULT = 'P55DZ_A_FACE_QUADRATURE_RESULTS.zip'
SEALED = ('A_MEASURED.npz','ALL625_SOURCE_AUDIT.jsonl','SOURCE_QUALITY.json','A_ENDPOINT_COMPATIBILITY.json',
          'ACTUAL_QUERY_CONTROL.json','QUERY_COVERAGE.json','KERNEL_CONTROL.json','GPU_RUNTIME.json',
          'MIDPOINT_ARCHIVE_CONTROL.json','QUERY_SCOPE.json','STAGE_RESOURCES.json')


def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def cached(experiment, key):
    seals = list(experiment.glob('attempt_*/COMPLETE.json'))
    if not seals:
        return None
    if len(seals)!=1:
        raise kit.EvidenceError('More than one completed measurement for the same input hash')
    seal = kit.read(seals[0])
    if seal['identity']!=key or set(seal['files'])!=set(SEALED):
        raise kit.EvidenceError('Completed A seal has different inputs or file inventory')
    for n,digest in seal['files'].items():
        kit.verify(seals[0].parent/n,digest)
    return seals[0].parent


def pack(out, stage):
    members = {p.name:p for p in out.iterdir() if p.is_file() and p.suffix in ('.npz','.csv','.json','.log')}
    if stage is not None:
        members.update({f'A/{p.name}':p for p in stage.iterdir()
                        if p.is_file() and p.suffix in ('.json','.jsonl','.npz','.log')})
    kit.dump(out/'RESULT_CATALOG.json',{name:kit.sha(p) for name,p in members.items()})
    tmp = out/(RESULT+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,path in members.items():
            archive.write(path,'results/'+name)
        archive.write(out/'RESULT_CATALOG.json','results/RESULT_CATALOG.json')
        for name in ('MANIFEST.json',*kit.read(HERE/'MANIFEST.json')['files']):
            archive.write(HERE/name,'package/'+name)
    destination = out/RESULT
    tmp.replace(destination)
    print('RESULT_ZIP:',destination,flush=True)


def failure_code(exc):
    if isinstance(exc,(kit.ResourceError,MemoryError)) or type(exc).__name__ in ('ResourceBlocked','OutOfMemoryError'):
        return 4
    if isinstance(exc,(kit.EvidenceError,BlockingIOError)) or type(exc).__name__=='ExistingEvidence':
        return 5
    if isinstance(exc,kit.QualityError) or type(exc).__name__=='QualityFailure':
        return 3
    return 2


def controller(run):
    import fcntl
    import resource
    from dz_report import score

    t0 = time.monotonic()
    out = OUT/('report_'+stamp())
    out.mkdir(parents=True)
    stage = None
    scope = {'case_id':CASE,'run_requested':run,'measurement_completed':False,'reused_measurement':False,
             'new_LW_queries':0,'new_local_FDTD_steps':0,'new_scatter_queries':0,'new_Boris_steps':0,
             'new_WarpX_steps':0,'new_B2_runs':0,'new_C_runs':0}
    rc = 2
    try:
        cfg,obs,parents,required = verify_inputs()
        manifest = kit.sha(HERE/'MANIFEST.json')
        seed = [manifest,*(v for _,v in sorted(cfg['locked_files'].items()))]
        key = hashlib.sha256(''.join(seed).encode('ascii')).hexdigest()
        scope['experiment_identity'] = key
        kit.dump(out/'INPUT_HASHES.json',{'delivery_manifest_SHA256':manifest,'frozen_inputs':cfg['locked_files'],
                                         'original_archive_provenance':parents})
        kit.dump(out/'PLAN.json',{'required_free_GiB':required,'runtime_reserve_GiB':8,
             'source_history_rows':625,'source_intervals':624,'observation_frames':288,'observations':76,
             'real_rotation_and_G8_control_frames':CHECK_FRAMES,'exact_DY_overlap_points_frames':[27,91]})
        experiment = OUT/'experiments'/key[:20]
        experiment.mkdir(parents=True,exist_ok=True)
        with (experiment/'LOCK').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            stage = cached(experiment,key)
            gpu = kit.gpu_resources(out,required) if stage is None else None
            print('P55DZ_PREFLIGHT_READY',gpu['uuid'] if gpu else 'SEALED_A',flush=True)
            rc = 0
            if run:
                if stage is None:
                    from dz_measure import measure

                    stage = experiment/('attempt_'+stamp())
                    stage.mkdir()
                    cp = kit.cu_context(stage,gpu,required)
                    guard = kit.Monitor(cp)
                    try:
                        measure(cp,cfg,obs,stage,guard)
                    finally:
                        kit.dump(stage/'STAGE_RESOURCES.json',guard.report())
                    kit.dump(stage/'COMPLETE.json',{'identity':key,'files':{n:kit.sha(stage/n) for n in SEALED}})
                    if cached(experiment,key)!=stage:
                        raise kit.EvidenceError('A measurement is missing its sealed stage')
                else:
                    scope['reused_measurement'] = True
                rc = score(out,stage,obs,parents)
                scope['measurement_completed'] = True
    except KeyboardInterrupt:
        rc = 130
        scope['error'] = 'Interrupted at the foreground terminal'
    except Exception as exc:
        rc = failure_code(exc)
        scope['error'] = repr(exc)
        (out/'FAILURE.log').write_text(traceback.format_exc(),encoding='utf-8')
        traceback.print_exc()
    finally:
        kit.dump(out/'RUN_SCOPE.json',{**scope,'exit_code':rc,'wall_seconds':time.monotonic()-t0,
                  'measurement_directory':stage,'host_peak_RSS_GiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})
        pack(out,stage)
        print('PYTHON_EXIT_CODE:',rc,flush=True)
    return rc


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true',help='Measure all original A samples or verify and reuse sealed results')
    sys.exit(controller(parser.parse_args().run))
