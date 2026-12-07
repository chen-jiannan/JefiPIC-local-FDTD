"""Regenerate one original source history, then query all original A samples."""

import time
from pathlib import Path

import numpy as np

import kit
from dz_case import CHECK_FRAMES, EVIDENCE, N_SOURCE, TICKS, endpoint, parity, same_receipts


ROTATIONS = ((1,2,0),(2,0,1))


def measure(cp, cfg, obs, out, guard):
    from local_branch import physical_import, source_setup, volume_source

    x,v,q,cloud,_,_ = source_setup(cfg)
    from EMsolver import cuda_functions
    import clock_kernels
    from dz_controls import small_control
    from dz_query import Query, coverage

    if Path(clock_kernels.__file__).resolve()!=(kit.AY/'clock_kernels.py').resolve():
        raise kit.EvidenceError('Natural-clock kernels differ from the registered source')
    kit.dump(out/'KERNEL_CONTROL.json',{'independent_Cartesian':small_control(cp),
        'native_clock_kernel_SHA256':kit.sha(Path(clock_kernels.__file__)),
        'frozen_geometry_and_distance':physical_import(cuda_functions,cfg['locked_files'])})
    p = cfg['physics']
    h,dt = p['source_h'],p['dt']
    shape = tuple(p['crop_shape'])
    left = np.asarray(p['crop_global_start'],dtype=np.float64)*h
    spacing = np.full(3,h)
    points = obs['points']+np.asarray(p['native_embedded_shift'])
    source = volume_source(cp,cfg,x,v,q,out,guard)
    start = time.monotonic()
    checks = []
    try:
        last = [cp.full(a.shape[1],-1,dtype=cp.int16) for a in source.hist]
        for k in range(N_SOURCE):
            source.store(k)
            for arr,a in zip(last,source.hist):
                cp.copyto(arr,np.int16(k),where=a[k]!=0.)
            if k:
                checks.append(endpoint(cp,source.hist,shape,k,h,dt))
            if k%50==0 or k==N_SOURCE-1:
                print(f'P55DZ V032 {k+1}/{N_SOURCE} source slots',flush=True)
        same_receipts(out/'ALL625_SOURCE_AUDIT.jsonl',kit.read(EVIDENCE/'TRAJECTORY_RECEIPTS.json'),
                      np.r_[np.full(len(x),q),np.full(len(x),-q)])
        audit = source.audit.report()
        strict_endpoint = [r['slot']-1 for r in checks if r['relative_subtraction']>1e-8]
        tail_zero = all(not bool(cp.any(a[N_SOURCE:]!=0.)) for a in source.hist)
        kit.dump(out/'A_ENDPOINT_COMPATIBILITY.json',checks)
        passed = (source.last==N_SOURCE-1 and audit['samples']==N_SOURCE-1 and len(checks)==N_SOURCE-1
                  and audit['exact_CIC_face_continuity_pass'] and audit['rho_history_roundoff_consistency_pass']
                  and tail_zero and not strict_endpoint and not source.strict_failed)
        kit.dump(out/'SOURCE_QUALITY.json',{'status':'PASS' if passed else 'FAIL',
            'source_slots':source.last+1,'particle_cloud':cloud,'V032_audit':audit,
            'all625_position_and_velocity_hashes_and_all_charges_match':True,
            'fixed_global_crop_exterior_exact_zero':True,'tail_all_zero':tail_zero,
            'strict_deposition_intervals_over_1e_8':source.strict_failed,
            'P55AA_endpoint_intervals_over_1e_8':strict_endpoint,
            'source_wall_seconds':time.monotonic()-start})
        if not passed:
            raise kit.QualityError('Source continuity, density endpoints or trajectory history failed')
        all_ids = [cp.asnumpy(a) for a in source.ids(N_SOURCE-1)]
        direct_support = coverage(points,all_ids,shape,left,spacing,dt)
        kit.dump(out/'QUERY_COVERAGE.json',{'native_layouts':direct_support,
            'all_A_samples':len(points)*len(TICKS),'latest_committed_source_row':N_SOURCE-1,
            'latest_observation_source_tick':int(TICKS[-1]),
            'availability':'use only rows committed by each query time; no wrap or extrapolation'})
        query = Query(cp,shape,left,spacing,source.hist,source.first_active,last,all_ids,dt)
        midpoint = []
        for i in CHECK_FRAMES:
            guard()
            tick = int(TICKS[i])
            midpoint.append(query.evaluate(points,tick,tick,order=0))
        mid = np.asarray(midpoint)
        mid_check = parity(mid,obs['P55AA_NATIVE_MIDPOINT'][list(CHECK_FRAMES)])
        kit.dump(out/'MIDPOINT_ARCHIVE_CONTROL.json',{'frames':CHECK_FRAMES,'points':76,'comparison':mid_check})
        if not mid_check['pass']:
            raise kit.QualityError('Native midpoint control no longer reproduces the original A archive')
        print('P55DZ MIDPOINT_CONTROL_PASS',flush=True)
        start = time.monotonic()
        result, finer, rotated = [], [], []
        for i,tick in enumerate(TICKS):
            guard()
            result.append(query.evaluate(points,int(tick),int(tick)))
            if i in CHECK_FRAMES:
                finer.append(query.evaluate(points,int(tick),int(tick),order=8))
                rotated.append([query.evaluate(points,int(tick),int(tick),rotation=r) for r in ROTATIONS])
            if (i+1)%12==0 or i==len(TICKS)-1:
                print(f'P55DZ A FACE QUADRATURE {i+1}/{len(TICKS)} frames, all 76 points',flush=True)
        np.savez_compressed(out/'A_MEASURED.npz',G4=np.asarray(result),points=obs['points'],times=obs['times'],
                            G8_controls=np.asarray(finer),cyclic_G4_controls=np.asarray(rotated),
                            midpoint_controls=mid,control_frames=CHECK_FRAMES,rotations=ROTATIONS)
        kit.dump(out/'QUERY_SCOPE.json',{'frames':len(result),'points':len(points),
            'new_LW_queries':0,'new_Boris_steps':0,'new_B2_steps':0,'new_C_steps':0,
            'wall_seconds':time.monotonic()-start})
    finally:
        source.stream.close()
