"""Drive the original P55DS/DY local chain with the P55DZ incident integrand."""

import sys
import time
from pathlib import Path

import numpy as np

from ea_case import DZ, EVIDENCE
from kit import (AY, DT, FINE_DT, HOST, LOCAL_DT, N_FACE, N_LOCAL, N_SOURCE, N_SURFACE,
                 EvidenceError, QualityError, arrays, dump, metrics, read, same, sha)
from local_branch import build_case, physical_import, publish, source_setup, volume_source
from yee_sigma import ClosedYeeSigma


SURFACE_COLUMNS = ['old_total','closed_total','incident','scattered_closed',
                   'scattered_volume','transfer_abs_residual']


def populate(cp, cfg, source, x, q, out, endpoint, same_receipts):
    p = cfg['physics']
    last = [cp.full(a.shape[1],-1,dtype=cp.int16) for a in source.hist]
    audits = []
    start = time.monotonic()
    for tick in range(N_SOURCE):
        source.store(tick)
        for end,a in zip(last,source.hist):
            cp.copyto(end,np.int16(tick),where=a[tick]!=0.)
        if tick:
            audits.append(endpoint(cp,source.hist,tuple(p['crop_shape']),tick,p['source_h'],FINE_DT))
        if tick%50==0 or tick==N_SOURCE-1:
            print(f'P55EA V032 SOURCE {tick+1}/{N_SOURCE}',flush=True)
    records = read(DZ/'evidence'/'TRAJECTORY_RECEIPTS.json')
    same_receipts(out/'ALL625_SOURCE_AUDIT.jsonl', records, np.r_[np.full(len(x),q),np.full(len(x),-q)])
    audit = source.audit.report()
    strict_endpoints = [r['slot']-1 for r in audits if r['relative_subtraction']>1e-8]
    tail_zero = all(not bool(cp.any(a[N_SOURCE:]!=0.)) for a in source.hist)
    passed = (source.last==N_SOURCE-1 and audit['samples']==N_SOURCE-1 and len(audits)==N_SOURCE-1
              and audit['exact_CIC_face_continuity_pass'] and audit['rho_history_roundoff_consistency_pass']
              and tail_zero and not strict_endpoints and not source.strict_failed)
    dump(out/'A_ENDPOINT_COMPATIBILITY.json',audits)
    dump(out/'SOURCE_QUALITY.json',{'status':'PASS' if passed else 'FAIL',
        'source_rows':source.last+1,'particles_per_species':len(x),'all_trajectory_hashes_matched':True,
        'continuity':audit,'strict_deposition_intervals_over_1e_8':source.strict_failed,
        'P55AA_endpoint_intervals_over_1e_8':strict_endpoints,'explicit_tail_zero':tail_zero,
        'fixed_global_absolute_exterior_zero':True,'GPU_history_retained_in_process_only':True,
        'source_wall_seconds':time.monotonic()-start})
    if not passed:
        raise QualityError('Incomplete source or original V032 continuity and endpoint quality failed')
    return last,[cp.asnumpy(a) for a in source.ids(N_SOURCE-1)]


def check_incident(cp, operator, original, parity, case, patch, shift, points, steps, out, guard):
    matched = arrays(EVIDENCE/'MATCHED_DIRECT_AND_DY_SCATTER.npz')
    check = []
    for step in steps:
        tick = 4*int(step)
        values,_ = operator.evaluate(points,tick,tick,guard)
        check.append(values)
    check = np.asarray(check)
    reference = matched['DZ_G4']
    pre = parity(check,reference)
    accuracy = metrics(check,matched['LW'])
    gate = all(accuracy[k]['relative_L2'] is not None and accuracy[k]['relative_L2']<.05 for k in ('E','B'))
    dump(out/'PRE_LOCAL_COMPARISON.json',{'DZ_A_27x91_all_six_parity':pre,'aggregate_E_B_below_5_percent':gate,
        'P55EA_vs_LW':accuracy,'P55DY_vs_LW':metrics(matched['DY_incident'],matched['LW']),
        'P55EA_vs_P55DY':metrics(check,matched['DY_incident'])})
    np.savez_compressed(out/'INCIDENT.npz',original=check,times=matched['times'],points=matched['points'])
    if not pre['pass'] or not gate:
        raise QualityError('Pre-local 27-point P55DZ reproduction or LW check failed')

    samples = [np.linspace(s.start,s.stop-1,7,dtype=np.int64)
               for s in (case.face_slice(k) for k in range(6))]
    selected = np.unique(np.concatenate([patch]+samples))
    wall = case.xyz[selected]+shift
    wall_check = []
    for tick in (0,218,326,434):
        guard()
        lhs,counts = operator.evaluate(cp.asarray(wall),tick,tick,guard)
        rhs = original.evaluate(wall,tick,tick)
        wall_check.append({'source_tick':tick,'tiled_vs_unmodified_DZ':parity(lhs,rhs),
                           'unmodified_DZ_max_abs':float(np.max(np.abs(rhs))),
                           'all_vs_dispatched_point_tiles_by_layout':counts})
    dump(out/'SIX_FACE_OPERATOR_CONTROL.json',{'selected_native_indices':selected,'points':case.xyz[selected],
        'checks':wall_check,'reduction':'spatial/temporal tile selection with conservative zero-only bound'})
    if not all(r['tiled_vs_unmodified_DZ']['pass'] for r in wall_check) or wall_check[-1]['unmodified_DZ_max_abs']<=0.:
        raise QualityError('Six-face control failed pointwise compatibility with original P55DZ')
    print('P55EA_PRE_LOCAL_INCIDENT_VERIFIED',flush=True)


def run(cp,cfg,locked,refs,out,guard):
    av,_,_,_,steps,_ = refs
    x,v,q,cloud,certify,_ = source_setup(cfg)
    sys.path.insert(0,str(DZ))
    from EMsolver import cuda_functions
    from clock_kernels import __file__ as clock_file
    from dz_case import endpoint, parity, same_receipts
    from dz_controls import small_control
    from dz_query import Query, coverage
    from ea_tiled_query import TiledQuery

    if Path(clock_file).resolve()!=(AY/'clock_kernels.py').resolve():
        raise EvidenceError('Wrong natural clock implementation')
    case,geom,diag,patch,streaming,solver = build_case(cfg,av,locked)
    p = cfg['physics']
    shape = tuple(p['crop_shape'])
    h = p['source_h']
    shift = np.asarray(p['native_embedded_shift'])
    left = np.array(p['crop_global_start'])*h
    spacing = np.full(3,h)
    gap = float(np.min(case.xyz[:,0])+shift[0]-left[0]-shape[0]*h)
    if gap<=2*FINE_DT:
        raise QualityError('Native source body/patch may reach uncommitted rows on a PEC face')
    same(case.normal[patch],np.broadcast_to(np.array([-1.,0.,0.]),(len(patch),3)))
    dump(out/'GEOMETRY_AND_CLOUD.json',{'geometry':diag,'cloud':cloud,'all_face_min_crop_x_gap':gap,
        'geometry_certificate':certify(cfg,x,v,av['points'],case.xyz[patch])})
    dump(out/'QUERY_CONTROL.json',{'DZ_independent_CPU_quadrature':small_control(cp),
        'DZ_manifest_SHA256':sha(DZ/'MANIFEST.json'),'frozen_geometry':physical_import(cuda_functions,locked),
        'natural_clock_file':clock_file,'natural_clock_SHA256':sha(Path(clock_file))})
    source = volume_source(cp,cfg,x,v,q,out,guard)
    try:
        last,ids = populate(cp,cfg,source,x,q,out,endpoint,same_receipts)
        points = np.asarray(av['points']+shift)
        coverage_direct = coverage(points,ids,shape,left,spacing,FINE_DT)
        dump(out/'DIRECT_CAUSAL_COVERAGE.json',{'native_layouts':coverage_direct,'last_row':N_SOURCE-1})
        operator = TiledQuery(cp,shape,left,spacing,source.hist,source.first_active,last,ids,FINE_DT)
        original = Query(cp,shape,left,spacing,source.hist,source.first_active,last,ids,FINE_DT)
        check_incident(cp,operator,original,parity,case,patch,shift,cp.asarray(points),steps,out,guard)
        del original
        advance_local(case,geom,patch,streaming,solver,locked,out,guard,cp.asarray(case.xyz+shift),operator)
    finally:
        source.stream.close()


def advance_local(case,geom,patch,streaming,solver,locked,out,guard,points,operator):
    local = streaming.StreamingLocalFDTD(HOST,case,geom,solver.SolverConfig(cfl=.5))
    physical_import(local.core,locked)
    if abs(local.dt-LOCAL_DT)>2e-15:
        raise QualityError('Local time step differs from the P55DY clock')
    extractor = ClosedYeeSigma(case,geom)
    path = out/'SURFACE_SIGMAK.npy'
    history = np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=(N_SURFACE,N_FACE,4))
    flux,patch_rows,patch_incident,tiles = [],[],[],[]
    pending = None
    start = time.monotonic()
    try:
        for i in range(N_LOCAL):
            tick = 2*i
            guard()
            # Each original face keeps its exact row identities. Work selection
            # only rules out rigorously empty source tiles for individual rows.
            incident = np.empty((N_FACE,6),dtype=np.float64)
            counts = np.zeros((4,2),dtype=np.int64)
            for k in range(6):
                span = case.face_slice(k)
                incident[span],tile_counts = operator.evaluate(points[span],tick,tick,guard)
                counts += tile_counts
            emitted = local.advance(i,incident)
            if i:
                rows,interval_flux = publish(emitted,pending,i,case.area_weight,case.normal)
                history[i-1] = rows
                flux.append(interval_flux)
                patch_rows.append(rows[patch])
            elif emitted is not None:
                raise QualityError('Local step zero emitted premature K')
            if i<N_SURFACE:
                pending = extractor.sample(local.fields,incident)
                patch_incident.append(incident[patch])
            d = local.diagnostics()
            if not np.isfinite(d['max_abs_field']) or d['max_boundary_relative_residual']>1e-8:
                raise QualityError(f'Original boundary residual check failed at local step {i}')
            tiles.append(counts)
            if i%5==0 or i==N_LOCAL-1:
                print(f'P55EA LOCAL {i+1}/{N_LOCAL} source row {tick} '
                      f'six-face rows {N_FACE}; active tiles {counts[:,1].sum()}',flush=True)
        if local.steps!=N_LOCAL or len(flux)!=N_SURFACE or np.any(history[0]!=0.):
            raise QualityError('Local, 217-frame surface or zero-initialization gate failed')
    finally:
        history.flush()
        del history

    archive = arrays(EVIDENCE/'DY_CENTRAL_SURFACE.npz')
    same(archive['points'],case.xyz[patch])
    same(archive['times'],case.times[:-1])
    np.savez_compressed(out/'CENTRAL_SURFACE.npz',times=case.times[:-1],points=case.xyz[patch],
                        sigmaK=np.asarray(patch_rows),incident=np.asarray(patch_incident),
                        flux=np.asarray(flux),columns=SURFACE_COLUMNS)
    dump(out/'SURFACE_HISTORY.json',{'path':str(path),'sha256':sha(path),'shape':[N_SURFACE,N_FACE,4],
                                    'source_spec':case.metadata['source5_spec']})
    dump(out/'LOCAL_AND_SOURCE_QUALITY.json',{'source':read(out/'SOURCE_QUALITY.json'),
        'local_advances':local.steps,'surface_rows':len(flux),'full_face_coverage':N_FACE,
        'diagnostics':local.diagnostics(),'local_wall_seconds':time.monotonic()-start,
        'all_vs_dispatched_point_tiles_by_layout_and_step':np.asarray(tiles),
        'new_LW_queries':0,'new_Boris_steps':0,'new_WarpX_steps':0})
