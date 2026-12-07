"""Deposit the original prescribed cloud once and advance the refined PEC box."""
from pathlib import Path

import numpy as np

from kit import (AY, BD, HOST, CASE_ID, DT, FINE_DT, LOCAL_DT, LOCAL_H, N_FACE, N_LOCAL,
                 N_SOURCE, N_SURFACE, OFFSETS, EvidenceError, QualityError, anchors, arrays, dump,
                 parent_module_path, read, requested_frames, same, sha, verify)
from yee_sigma import ClosedYeeSigma


def positions(spec):
    axes = [left+(np.arange(n)+.5)*h for n,h,left in zip(spec['shape'], spec['spacing'], spec['left_boundary'])]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1,3)


def lattice(points, spacing, shift):
    shape = tuple(len(np.unique(points[:, axis])) for axis in range(3))
    origin = points.min(axis=0) - .5*spacing
    spec = {'shape':shape, 'spacing':(spacing,)*3, 'left_boundary':tuple(origin+shift)}
    same(positions(spec), points+shift)
    return spec


def physical_import(module, locked):
    path = str(Path(module.__file__).resolve())
    if path not in locked:
        raise EvidenceError(f'Physical import outside the frozen source tree: {path}')
    verify(Path(path), locked[path])
    return {'path':path, 'sha256':locked[path]}


def source_setup(cfg):
    parent_module_path(AY)
    from common import load_case
    from geometry import certify
    from motion import state

    x, v, q, cloud = load_case(cfg)
    if cloud != read(AY/'evidence'/'AV_CLOUD.json'):
        raise EvidenceError('All-particle input differs from P55AV/P55AY')
    p = cfg['physics']
    if (p['dt'] != FINE_DT or p['coarse_dt'] != DT or p['source_slots'] != N_SOURCE
            or p['source_h'] != .004 or p['plane'] != .71 or np.linalg.norm(v, axis=1).max() >= 1.):
        raise EvidenceError('Registered source extent, time or speed differs')
    return x, v, q, cloud, certify, state


def minimum_segment_distance(points, x, last):
    displacement = last-x
    length2 = np.sum(displacement**2, axis=1)
    distance = float('inf')
    for point in points:
        along = np.sum((point-x)*displacement, axis=1)
        alpha = np.clip(np.divide(along, length2, out=np.zeros_like(along), where=length2>0),0,1)
        distance = min(distance, float(np.linalg.norm(point-x-alpha[:,None]*displacement, axis=1).min()))
    return distance


def source_coverage(p, x, v, state, av, aligned, steps):
    requests = ((av['points'], steps), *((aligned['points'][g], steps+s) for g,s in enumerate(OFFSETS)))
    results = []
    for points, ticks in requests:
        latest_t = float(ticks[-1]*DT)
        # Motion follows a monotone displacement along a fixed straight line;
        # include the complete path through this observation time and static ions at x.
        last = state(x, v, latest_t, p['tau'])[0]
        distance = minimum_segment_distance(points,x,last) - 2*np.sqrt(3)*p['source_h']
        last_row = int(np.floor((latest_t-distance+1e-12)/FINE_DT))+2
        if distance <= 2*FINE_DT or last_row >= N_SOURCE:
            raise QualityError(f'Incoming query needs support beyond the reused 625-slot clock: {last_row}')
        results.append({'last_observation_time':latest_t, 'conservative_source_distance':float(distance),
                        'latest_possible_contributing_row':last_row, 'last_committed_row':N_SOURCE-1})
    return results


def build_case(ay, ref, locked):
    import legacy_analytic_case as original
    from jefipic_local_fdtd import case as cases
    from jefipic_local_fdtd import solver3d as solver
    from jefipic_support import streaming_local as streaming

    for mod in (cases, solver, streaming):
        physical_import(mod, locked)
    p = ay['physics']
    original.BOUNDS = np.asarray(p['bounds'])
    original.PLANE = p['plane']
    original.CASE_ID = CASE_ID
    original.obs_spec = lambda _: (None, ref['patch_points'])
    case, geom, diag, patch = original.make_surface(LOCAL_H,LOCAL_DT,N_SURFACE,cases.SurfaceCase,
                                                     cases.build_local_geometry,cases.validate_geometry)
    bank = arrays(BD/'evidence'/'BB_H004_GEOMETRY.npz')
    for k, values in (('xyz',case.xyz),('normal',case.normal),('area',case.area_weight),
                      ('face_shapes',case.face_shapes),('face_offsets',case.face_offsets),('patch',patch)):
        same(values,bank[k])
    same(case.times[:-1],bank['times'])
    if (case.T,case.N,tuple(geom.shape),geom.pml_cells,geom.guard_cells) != (218,N_FACE,(113,325,325),20,16):
        raise EvidenceError('Fine P55BB local geometry has changed')
    return case,geom,diag,patch,streaming,solver


def volume_source(cp, cfg, x, v, q, out, guard):
    from cloud_source import CloudSource

    class PrescribedSource(CloudSource):
        def __init__(self):
            super().__init__(cp,cfg,x,v,q,out,guard)
            self.first_active = [cp.full(a.shape[1],N_SOURCE,dtype=cp.int16) for a in self.hist]

        def store(self, tick):
            super().store(tick)
            for first, history in zip(self.first_active,self.hist):
                cp.copyto(first,np.int16(tick),where=(first==N_SOURCE)&(history[tick]!=0.))

        def ids(self, tick):
            return [cp.flatnonzero(first<=tick).astype(cp.int64,copy=False) for first in self.first_active]

    return PrescribedSource()


def publish(emitted, pending, tick, area, normal):
    if emitted is None or emitted.index != tick-1 or abs(emitted.time-(tick-1)*LOCAL_DT)>2e-14:
        raise QualityError('Finalized half-step K index/time differs from the native local clock')
    result = emitted.sigmaK.copy()
    old_sigma = result[:,0].copy()
    result[:,0] = pending.sigma
    q = float(pending.sigma @ area)
    old_q = float(old_sigma @ area)
    scale = pending.absolute_scattered_flux + float(np.abs(pending.sigma) @ area)
    error = abs(q-pending.incident_flux-pending.scattered_flux)
    if error > 5e-14*scale or not np.isfinite(result).all():
        raise QualityError('Closed Yee conservative transfer failed')
    nk = float(np.max(np.abs(np.sum(result[:,1:]*normal,axis=1))))
    if nk>1e-12*max(float(np.linalg.norm(result[:,1:],axis=1).max()),1e-300):
        raise QualityError('Surface K tangential residual exceeded its original tolerance')
    return result, [old_q,q,pending.incident_flux,pending.scattered_flux,pending.volume_flux,error]


def run(cp, cfg, locked, refs, out, guard):
    from half_clock_query import Retarded, control, pre_local_checks

    av, ay, aligned, _, steps, _ = refs
    x,v,q,cloud,certify,state = source_setup(cfg)
    from EMsolver import cuda_functions
    from clock_kernels import __file__ as clock_module

    if Path(clock_module).resolve() != (AY/'clock_kernels.py').resolve():
        raise EvidenceError('Wrong P55AY natural clock import')
    case, geom, diag, patch, streaming, solver = build_case(cfg,av,locked)
    cert = certify(cfg,x,v,av['points'],case.xyz[patch])
    coverage = source_coverage(cfg['physics'],x,v,state,av,aligned,steps)
    dump(out/'GEOMETRY_AND_CLOUD.json',{'geometry':diag,'cloud':cloud,'geometry_certificate':cert,
                                        'incident_coverage':coverage})
    dump(out/'QUERY_CONTROL.json',{'six_component_independent_CPU':control(cp),
        'frozen_geometry_functions':physical_import(cuda_functions,locked),
        'AY_clock_kernel_path':clock_module,'AY_clock_kernel_sha256':sha(Path(clock_module))})
    p = cfg['physics']
    shift = np.asarray(p['native_embedded_shift'])
    left = np.array(p['crop_global_start'])*p['source_h']
    src = {'shape':tuple(p['crop_shape']),'spacing':(p['source_h'],)*3,'left_boundary':tuple(left)}
    face_gap = float(np.min(case.xyz[:,0])+shift[0]-left[0]-p['crop_shape'][0]*p['source_h'])
    if face_gap <= 2*FINE_DT:
        raise QualityError('Face query could consume an uncommitted natural-half stencil')
    face_specs = [(case.face_slice(k),lattice(case.xyz[case.face_slice(k)],LOCAL_H,shift)) for k in range(6)]
    front_span, front = face_specs[0]
    if front_span.start!=0 or np.any(patch>=front_span.stop):
        raise EvidenceError('P55DR central nodes are outside the registered front face')
    dq, old_surface, dr = anchors()
    central_ids = cp.asarray(patch,dtype=cp.int64)
    source = volume_source(cp,cfg,x,v,q,out,guard)
    retarded = Retarded(cp,src,source.hist,FINE_DT)
    try:
        # Prescribed trajectories allow depositing once before FDTD. All queries are still gated
        # by the available row at the requested time, and face support matches chronological DQ.
        for tick in range(N_SOURCE):
            source.store(tick)
            if tick%50==0 or tick==N_SOURCE-1:
                print(f'P55DS V032 SOURCE {tick+1}/{N_SOURCE}',flush=True)
        audit = source.audit.report()
        if (source.last!=N_SOURCE-1 or audit['samples']!=N_SOURCE-1 or
                not audit['exact_CIC_face_continuity_pass'] or not audit['rho_history_roundoff_consistency_pass'] or
                any(bool(cp.any(a[N_SOURCE:]!=0.)) for a in source.hist)):
            raise QualityError('Incomplete V032 source, continuity or explicit zero prehistory')

        def evaluate(points, step):
            guard()
            tick = 4*step
            available = min(tick,N_SOURCE-1)
            return retarded.evaluate(lattice(points,.02,shift),tick,source.ids(available),available)

        wall = []
        for tick in dr['source_time_ticks']:
            guard()
            wall.append(retarded.evaluate(front,int(tick),source.ids(int(tick)),int(tick),central_ids))
        wall = np.asarray(wall)
        incoming, incoming_aligned = requested_frames(evaluate,av,aligned,steps)
        np.savez_compressed(out/'INCIDENT.npz',original=incoming,aligned=incoming_aligned,
                            times=steps*DT,points=av['points'],aligned_times=aligned['times'],aligned_points=aligned['points'])
        pre_local_checks(out,incoming,case.times[dr['source_time_ticks']//2],case.xyz[patch],wall,dr,dq,ay,av,steps)
        print('P55DS_PRE_LOCAL_INCIDENT_VERIFIED',flush=True)
        local = streaming.StreamingLocalFDTD(HOST,case,geom,solver.SolverConfig(cfl=.5))
        physical_import(local.core, locked)
        if abs(local.dt-LOCAL_DT)>2e-15:
            raise QualityError('Actual local dt differs from refined P55BB dt')
        extractor = ClosedYeeSigma(case,geom)
        history = np.lib.format.open_memmap(out/'SURFACE_SIGMAK.npy',mode='w+',dtype=np.float64,
                                            shape=(N_SURFACE,N_FACE,4))
        flux, patch_rows, patch_incident, source_counts = [], [], [], []
        pending = None
        try:
            for i in range(N_LOCAL):
                tick = 2*i
                guard()
                ids = source.ids(tick)
                incident = np.zeros((N_FACE,6),dtype=np.float64)
                for span, spec in face_specs:
                    incident[span] = retarded.evaluate(spec,tick,ids,tick)
                emitted = local.advance(i,incident)
                if i:
                    rows, interval_flux = publish(emitted,pending,i,case.area_weight,case.normal)
                    history[i-1] = rows
                    flux.append(interval_flux)
                    patch_rows.append(rows[patch])
                elif emitted is not None:
                    raise QualityError('Local step zero emitted premature K')
                if i<N_SURFACE:
                    pending = extractor.sample(local.fields,incident)
                    patch_incident.append(incident[patch])
                diagnostics = local.diagnostics()
                if (not np.isfinite(diagnostics['max_abs_field']) or diagnostics['max_boundary_relative_residual']>1e-8):
                    raise QualityError('Local Yee PEC boundary quality failed')
                source_counts.append([int(a.size) for a in ids])
                if i%10==0 or i==N_LOCAL-1:
                    print(f'P55DS LOCAL {i+1}/{N_LOCAL}, V032 row {tick}, six-face rows {N_FACE}',flush=True)
            if local.steps!=N_LOCAL or len(flux)!=N_SURFACE or np.any(history[0]!=0.):
                raise QualityError('Incomplete local field coverage or first surface row is nonzero')
        finally:
            history.flush()
            del history

        patch_incident = np.asarray(patch_incident)
        registered_rows = dr['source_time_ticks']//2
        same(case.times[registered_rows],dr['times'])
        same(old_surface['times'],case.times[:-1])
        wall_delta = np.abs(patch_incident[registered_rows]-wall)
        mixed = float(np.max(wall_delta/(1e-10+2e-6*np.abs(wall))))
        if mixed>1.:
            raise QualityError('Incident field consumed by local FDTD differs from the verified wall route')
        np.savez_compressed(out/'CENTRAL_SURFACE.npz',times=case.times[:-1],points=case.xyz[patch],
                            sigmaK=np.asarray(patch_rows),incident=patch_incident,flux=np.asarray(flux),
                            columns=np.array(['old_total','closed_total','incident','scattered_closed',
                                              'scattered_volume','transfer_abs_residual']))
        dump(out/'SURFACE_HISTORY.json',{'path':str(out/'SURFACE_SIGMAK.npy'),'sha256':sha(out/'SURFACE_SIGMAK.npy'),
                                         'shape':[N_SURFACE,N_FACE,4],'source_spec':case.metadata['source5_spec']})
        dump(out/'LOCAL_AND_SOURCE_QUALITY.json',{'all_trajectory_hashes_matched':True,'particles_per_species':len(x),
             'source_rows':N_SOURCE,'continuity':audit,'strict_source_intervals_failed_at_1e_8':source.strict_failed,
             'strict_source_gate':'FAIL' if source.strict_failed else 'PASS','local_advances':N_LOCAL,
             'surface_rows':N_SURFACE,'diagnostics':local.diagnostics(),'full_face_coverage':N_FACE,
             'actual_wall_vs_precheck_six_components_max_abs':float(wall_delta.max()),
             'actual_wall_vs_precheck_max_mixed_tolerance_ratio':mixed,
             'min_max_support_counts_per_component':[np.min(source_counts,axis=0).tolist(),np.max(source_counts,axis=0).tolist()],
             'new_incoming_point_times':91*27+25*9,'new_Boris_steps':0,'new_WarpX_steps':0,'new_LW_queries':0})
    finally:
        source.stream.close()
