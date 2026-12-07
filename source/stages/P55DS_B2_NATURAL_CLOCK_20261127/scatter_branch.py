"""Replay the new surface history with the original P55BD mapper, TF4 and query."""
import numpy as np

from kit import (BD, ROOT, DT, FINE_DT, N_SURFACE, N_FACE, OFFSETS, EvidenceError,
                 QualityError, arrays, dump, parent_module_path, read, replay_slots,
                 requested_frames, same, verify)


def run(cp, cfg, refs, local, out, gpu, guard):
    parent_module_path(BD)
    from alignment import boundary_indices, cartesian, observer_view
    from native import (actual_imports, allocate, control, mapped_boundary, native_query,
                        store_interval)

    av, _, aligned, _, steps, _ = refs
    spec = cfg['histories']['BB_H004']['source5_spec']
    bank = arrays(BD/'evidence'/'BB_H004_GEOMETRY.npz')
    metadata = read(local/'SURFACE_HISTORY.json')
    path = local/'SURFACE_SIGMAK.npy'
    if metadata['source_spec'] != spec or metadata['shape'] != [N_SURFACE,N_FACE,4]:
        raise EvidenceError('Candidate geometry differs from qualified P55BB boundary registration')
    verify(path,metadata['sha256'])
    surface = np.load(path,mmap_mode='r',allow_pickle=False)
    if surface.shape != (N_SURFACE,N_FACE,4) or surface.dtype != np.float64 or np.any(surface[0]):
        raise EvidenceError('Invalid candidate surface history')
    ids = boundary_indices(spec,bank)

    def observer(points):
        spec = {'shape':[len(np.unique(points[:,axis])) for axis in range(3)],
                'spacing':[.02]*3,'left_boundary':(points.min(axis=0)-.01).tolist()}
        same(cartesian(spec),points)
        return spec

    anchor = observer(av['points'])
    last_indices = []
    coverage = []
    for points, clock in ((av['points'],steps), *((aligned['points'][g],steps+off) for g,off in enumerate(OFFSETS))):
        xyz = cartesian(observer(points))
        if np.max(xyz[:,0]) >= np.min(bank['xyz'][:,0]):
            raise QualityError('Interiority proof requires observers strictly in front of the PEC plane')
        distance = min(float(np.linalg.norm(bank['xyz']-point,axis=1).min()) for point in xyz)
        latest_t = float(clock[-1]*DT)
        upper = int(np.floor((latest_t-distance+1e-12)/FINE_DT))+1
        endpoint = (upper+3)//4
        if 2*endpoint >= N_SURFACE or upper>=replay_slots() or latest_t>=cfg['nonfront_observer_t_bound']:
            raise QualityError('TF4 causal history or plane-image validity window not covered')
        last_indices.append(endpoint)
        coverage.append({'last_observation_t':latest_t,'min_lattice_distance':distance,
                         'latest_upper_TF4_slot':upper,'latest_finalized_input_frame':2*endpoint})
    if max(last_indices)!=108 or [row['latest_upper_TF4_slot'] for row in coverage]!=[431,431,429,430]:
        raise EvidenceError('The registered original/aligned TF4 history extent changed')
    EMsolver,kernel,Mapper,Mutable,imports = actual_imports(cfg)
    dump(out/'ACTUAL_IMPORTS.json',imports)
    dump(out/'SCATTER_CONTROL.json',control(cp,EMsolver,kernel,Mutable,ROOT,gpu['uuid']))
    cp.get_default_memory_pool().free_all_blocks()
    guard()
    solver = allocate(EMsolver,spec,anchor,FINE_DT,replay_slots())
    mapper = Mapper(bank['area'],bank['face_shapes'],bank['face_offsets'],spec,bank['normal'])
    gpu_ids = cp.asarray(ids)
    previous, record = mapped_boundary(mapper,surface[0],ids,0)
    mapper_error = [record['abs_Q_J_integral_difference']]
    for i in range(1,max(last_indices)+1):
        guard()
        current, record = mapped_boundary(mapper,surface[2*i],ids,2*i)
        store_interval(cp,solver,i,previous,current,gpu_ids)
        mapper_error.append(record['abs_Q_J_integral_difference'])
        previous = current

    def evaluate(points, step):
        guard()
        return native_query(cp,kernel,observer_view(solver,observer(points)),4*step)

    original, grouped = requested_frames(evaluate,av,aligned,steps)
    if (original.shape!=(91,27,6) or grouped.shape!=(3,91,9,6) or not np.isfinite(original).all()
            or not np.isfinite(grouped).all() or np.linalg.norm(original)<1e-12):
        raise QualityError('Scatter waveform missing, zero or nonfinite')
    verify(path,metadata['sha256'])
    np.savez_compressed(out/'SCATTERED.npz',original=original,aligned=grouped,times=steps*DT,
                        points=av['points'],aligned_times=aligned['times'],aligned_points=aligned['points'])
    dump(out/'SCATTER_QUALITY.json',{'no_early_wrap':True,'coverage':coverage,'TF4_slots':replay_slots(),
         'actual_mapped_endpoints':max(last_indices)+1,'mapper_max_abs_integral_defect':np.max(mapper_error,axis=0).tolist(),
         'new_scattered_point_times':91*27+25*9,'reused_surface_sha256':metadata['sha256']})
