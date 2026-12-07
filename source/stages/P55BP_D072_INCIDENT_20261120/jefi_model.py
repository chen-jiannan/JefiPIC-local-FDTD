"""P55BK observer and driver around the original V032 and local-PEC kernels."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

from case_contract import C, EPS0, drive


BASE = Path(os.environ.get("JEFIPIC_DATA_GENERATION", "data_generation")).expanduser().resolve()
V036 = BASE / 'V036_farfield_distance_observation_scaling_V2'
JROOT = BASE / 'JefiPIC-charge_conservation'
RUNTIME = BASE / 'JefiPIC_Benchmark_A_Gate3_A0v004_refinedPEC_v008/v023_runtime'
HOST = RUNTIME / 'vendor/local_fdtd'
CC_PATH = V036 / 'v032_tools/200_cc_cic_face_deposition_v032.py'
SJ_PATH = V036 / 'v032_tools/201_staggered_jefi_v61_timeindex_v032.py'
COMMON_PATH = V036 / 'v035_tools/222_v035_common.py'


def grid(shape, spacing, lower):
    return dict(shape=tuple(map(int, shape)), spacing=(float(spacing),) * 3,
                left_boundary=tuple(map(float, lower)))


def geometry(cfg):
    """All original Yee nodal faces, x-/x+/y-/y+/z-/z+, with trapezoid areas."""
    box = np.array(cfg['box_m']) / cfg['length_scale_m']
    h = cfg['local_h_norm']
    shape = np.rint((box[1] - box[0]) / h).astype(int) + 1
    np.testing.assert_allclose(box[0] + (shape - 1) * h, box[1], atol=1e-14, rtol=0)
    nxyz = [box[0, k] + np.arange(shape[k]) * h for k in range(3)]
    positions, normals, areas, sizes, specs = [], [], [], [], []
    for face in range(6):
        axis, side = divmod(face, 2)
        coords = nxyz.copy()
        coords[axis] = np.array([box[side, axis]])
        xyz = np.stack(np.meshgrid(*coords, indexing='ij'), axis=-1).reshape(-1, 3)
        unit = np.eye(3)[axis] * (2 * side - 1)
        face_shape = [len(arr) for arr in coords]
        size = [n for k, n in enumerate(face_shape) if k != axis]
        u, v = (np.ones(n) for n in size)
        u[[0, -1]] = v[[0, -1]] = .5
        positions.append(xyz)
        normals.append(np.broadcast_to(unit, xyz.shape))
        areas.append((h * h * np.outer(u, v)).ravel())
        sizes.append(size)
        specs.append(grid(face_shape, h, xyz[0] - h / 2))
    faces = np.array(sizes)
    offsets = np.r_[0, np.cumsum(faces.prod(axis=1))]
    source_spec = grid(shape, h, box[0] - h / 2)
    source_spec['physical_surface_bounds'] = box.T.ravel().tolist()
    return np.concatenate(positions), np.concatenate(normals), np.concatenate(areas), faces, offsets, specs, source_spec


def load_frozen():
    sys.path[:0] = [str(JROOT), str(RUNTIME), str(HOST)]
    # Ray is an unused import in the original single-process EMsolver.
    try:
        import ray
    except ImportError:
        import types
        sys.modules['ray'] = types.ModuleType('ray')
    import cupy as cp
    from EMsolver import cuda_functions
    from EMsolver.solver import EMsolver
    from Particle_transport.main import pic_transport
    from jefipic_support.jefimenko_state import MutableRetardedJefimenko
    from jefipic_support.streaming_local import StreamingLocalFDTD
    from jefipic_support.source_mapper import SurfaceSourceMapper
    from jefipic_local_fdtd.case import SurfaceCase, build_local_geometry, validate_geometry
    from jefipic_local_fdtd.solver3d import SolverConfig

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load(CC_PATH, 'p55bk_deposit')
    load(SJ_PATH, 'p55bk_staggered')
    load(COMMON_PATH, 'p55bk_v035')
    return (cp, cuda_functions, EMsolver, pic_transport, MutableRetardedJefimenko, StreamingLocalFDTD,
            SurfaceSourceMapper, SurfaceCase, build_local_geometry, validate_geometry, SolverConfig)


class Queries:
    """Share histories between observation lattices. Kernels are the locked P55BF operators."""
    def __init__(self, cp, cf, sj, dt, length):
        self.cp, self.cf, self.sj, self.dt, self.length = cp, cf, sj, dt, length

    def __call__(self, hist, source, obs, tick, native_faces=None):
        cp = self.cp
        ns, no = (int(np.prod(s['shape'])) for s in (source, obs))
        coeff = float(np.prod(source['spacing'])) / (4. * np.pi)
        vals = [cp.zeros(no, dtype=cp.float64) for _ in range(6)]
        volume_pairs = ns * no
        self.cf.Jefimenko_kernel[(volume_pairs + 31) // 32, 32](
            *hist, self.length, 0, self.dt, tick * self.dt, no, ns, *obs['shape'], *source['shape'],
            *obs['spacing'], *source['spacing'], *obs['left_boundary'], *source['left_boundary'],
            *vals, coeff, -coeff, 1., volume_pairs, 0)
        if native_faces is not None:
            face_pairs = no * sum(a.shape[1] for a in native_faces)
            self.sj.staggered_current_atomic_v61[(face_pairs + 127) // 128, 128](
                *native_faces, self.length, self.dt, tick * self.dt, *source['shape'], no, *obs['shape'],
                *obs['spacing'], *source['spacing'], *obs['left_boundary'], *source['left_boundary'], *vals, 1.)
        return cp.stack([a * (coeff if k < 3 else -coeff) for k, a in enumerate(vals)], axis=1)


def buffer(s):
    return s.rho_GPU, s.Jx_GPU, s.Jy_GPU, s.Jz_GPU


def run(cfg, initial, pec, steps, guard, capture=None):
    (cp, cf, EMsolver, pic_transport, Mutable, Local, Mapper, SurfaceCase,
     build_local_geometry, validate_geometry, SolverConfig) = load_frozen()
    CC, SJ, H = (sys.modules[name] for name in ('p55bk_deposit', 'p55bk_staggered', 'p55bk_v035'))
    cp.cuda.Device(0).use()
    guard(cp)
    L, E0 = cfg['length_scale_m'], cfg['field_scale_V_m']
    F, dt = cfg['timefactor'], cfg['dt_norm']
    dtf = dt / F
    length = F * (steps + 2) + 8
    hs = cfg['jefi_source_h_norm']
    crop = grid(cfg['jefi_source_shape'], hs, cfg['jefi_source_left_norm'])
    lo = cp.asarray(crop['left_boundary'])
    hi = lo + hs * cp.asarray(crop['shape'])
    points = np.array(cfg['probes_m'])
    probe_specs = [grid((1, 1, 1), hs, p / L - hs / 2) for p in points]
    weights = cfg['macro_weight']
    charges_si = np.array([-cfg['charge_C'], cfg['charge_C']]) * weights
    masses_si = np.array([cfg['electron_mass_kg'], cfg['ion_mass_kg']]) * weights
    normalized_q = charges_si / (EPS0 * E0 * L**2)
    z = np.zeros_like(initial)
    dx = hs * L
    pic = pic_transport({0: initial, 1: initial}, {0: z, 1: z}, {0: z, 1: z}, cfg['dt_s'], charges_si,
                        np.ones(2), masses_si, *(np.asarray(crop['left_boundary']) * L), *crop['shape'],
                        dx, dx, dx, 0., 0., C, [False] * 3, [False] * 3)
    for s in range(2):
        if not bool(cp.all(pic.pos[s] == cp.asarray(initial)).item()) or bool(cp.any(pic.u[s]).item()):
            raise RuntimeError('Particle constructor changed shared initial positions or rest state')
    positions = [pic.pos[s] / L for s in range(2)]
    if capture is not None:
        capture.track[0] = [cp.asnumpy(p) for p in positions]
    solver = SJ.StaggeredJefimenkoV61(cp, EMsolver, crop, crop, dtf, length)
    incident_hist = buffer(solver.base)
    native = (solver.Jx_face_GPU, solver.Jy_face_GPU, solver.Jz_face_GPU)
    query = Queries(cp, cf, SJ, dtf, length)
    audit = H.ContinuityAudit()
    rho, jx, jy, jz = CC.deposit_initial_rho_gpu(cp, positions, normalized_q, crop, dtf)
    solver.store_tick(0, rho, jx, jy, jz)
    guard(cp)
    geom_record = None
    mapper_errors = np.zeros(3)
    if pec:
        xyz, normals, area, face_shapes, offsets, specs, surface = geometry(cfg)
        times = np.arange(steps + 1) * dt
        # StreamingLocalFDTD uses only the shape of this placeholder, plus geometry and times.
        payload = np.broadcast_to(0., (len(times), len(xyz), 6))
        case = SurfaceCase(HOST, times, payload, None, xyz, normals, np.repeat(np.arange(6), np.diff(offsets)),
                           area, face_shapes, offsets, {'source5_spec': surface})
        geom = build_local_geometry(case, cfg['local_pml_cells'], cfg['local_guard_cells'])
        geom_record = validate_geometry(case, geom)
        local = Local(HOST, case, geom, SolverConfig(cfl=cfg['local_cfl']))
        mapper = Mapper(area, face_shapes, offsets, surface, normals)
        # Identical capacity to main fields and zero initial history. The original
        # owner receives finalized sources and maintains the TF4 provisional interval.
        owner = Mutable(surface, probe_specs[3], dt, F, JROOT, os.environ['CUDA_VISIBLE_DEVICES'], history_coarse=steps + 2)
        if owner.history_len != length:
            raise RuntimeError('Scattered history capacity mismatch')
        scatter_hist = buffer(owner.solver)
        guard(cp)
    fields = np.zeros((steps + 1, len(points), 6))
    incident = np.zeros_like(fields)
    momentum = np.zeros((steps, 2, 3))
    push_scatter_peak = np.zeros(steps)
    min_margin, max_speed = float('inf'), 0.
    time_s = np.arange(steps + 1) * cfg['dt_s']
    for n, t in enumerate(time_s):
        tick = F * n
        guard(cp)
        if pec:
            exc = cp.concatenate([query(incident_hist, crop, o, tick, native) for o in specs])
            exc_cpu = cp.asnumpy(exc)
            if capture is not None:
                capture.incident[n] = exc_cpu
            emitted = local.advance(n, exc_cpu)
            if emitted is not None:
                if emitted.index != n - 1 or abs(emitted.time - (n - 1) * dt) > 2e-14:
                    raise RuntimeError('Finalized surface-sequence clock mismatch')
                if capture is not None:
                    capture.sigmak[emitted.index] = emitted.sigmaK
                srho, sj, md = H.mapper_diagnostics(mapper, case, emitted.sigmaK)
                mapper_errors = np.maximum(mapper_errors, [md['charge_integral_defect_norm'],
                        md['current_integral_defect_norm'], md['K_normal_leakage_rel']])
                owner.advance_with_finalized(srho, sj)
        for i, o in enumerate(probe_specs):
            f_inc = query(incident_hist, crop, o, tick, native)
            f_scat = query(scatter_hist, surface, o, tick) if pec else None
            f = f_inc + f_scat if pec else f_inc
            if capture is not None:
                capture.scatter[n, i] = cp.asnumpy(f_scat[0])
            incident[n, i] = cp.asnumpy(f_inc[0])
            fields[n, i] = cp.asnumpy(f[0])
        if n == steps:
            break
        push = query(incident_hist, crop, crop, tick, native)
        if pec:
            feedback = query(scatter_hist, surface, crop, tick)
            push_scatter_peak[n] = float(cp.max(cp.abs(feedback)).item())
            push += feedback
        push[:, :3] *= E0
        push[:, 3:] *= E0 / C
        # Uniform body force is added only to the Boris field interpolation input.
        push[:, 2] += drive(cfg, t)
        pic.proceed_one_step(*(cp.ascontiguousarray(push[:, i]) for i in range(6)), dx, dx, dx, *crop['shape'], 1)
        advanced = [pic.pos[s] / L for s in range(2)]
        if capture is not None:
            capture.track[n + 1] = [cp.asnumpy(p) for p in advanced]
            for s in range(2):
                dv = cp.max(cp.abs((advanced[s] - positions[s]) / dt - pic.velocity[s] / C))
                capture.drift_defect = max(capture.drift_defect, float(dv.item()))
        for s, xyz in enumerate(advanced):
            margin = float(cp.minimum(cp.min(xyz - lo), cp.min(hi - xyz)).item())
            min_margin = min(min_margin, margin)
            if not np.isfinite(margin) or margin <= hs:
                raise RuntimeError('A particle left the deposited cloud support or its one-cell guard')
            if len(xyz) != len(initial):
                raise RuntimeError('Particle count changed')
            max_speed = max(max_speed, float(cp.max(cp.linalg.norm(pic.velocity[s], axis=1)).item() / C))
            momentum[n, s] = cp.asnumpy(cp.sum(pic.u[s], axis=0)) * masses_si[s]
        _, _, _, _, rho = H.split_and_deposit(CC, cp, [solver], positions, advanced, normalized_q, crop, dtf, F,
                                              tick, rho, audit)
        positions = advanced
        if (n + 1) % 25 == 0:
            print('P55BK', 'PEC' if pec else 'FREE', n + 1, '/', steps, 'continuity', audit.worst_gate, flush=True)
    a = audit.report()
    if a['samples'] != steps * F or not a['exact_CIC_face_continuity_pass'] or not a['rho_history_roundoff_consistency_pass']:
        raise RuntimeError('V032 continuity or history roundoff gate failed: ' + str(a))
    if not (np.isfinite(fields).all() and np.isfinite(momentum).all()) or not max_speed < 1.:
        raise RuntimeError('Nonfinite / superluminal closed-loop state')
    field_units = np.array([E0] * 3 + [E0 / C] * 3)
    if capture is not None:
        capture.rho[:] = cp.asnumpy(incident_hist[0][:steps * F + 1])
        capture.scatter[:] *= field_units
    field_data = dict(steps=np.arange(steps + 1), field_t_s=time_s,
                      momentum_t_s=(np.arange(steps) + .5) * cfg['dt_s'], point_m=points,
                      fields_SI=fields * field_units, incident_SI=incident * field_units,
                      momentum_kg_m_s=momentum, counts=np.full((steps + 1, 2), len(initial), dtype=np.int64),
                      max_scatter_push_norm=push_scatter_peak)
    return field_data, dict(continuity=a, min_source_margin_norm=min_margin, max_particle_speed_over_c=max_speed,
                            local_geometry=geom_record, local_diagnostics=local.diagnostics() if pec else None,
                            mapper_max_defects=mapper_errors.tolist(), history_slots=length,
                            all_particles=len(initial) * 2, production_modules_modified=False)
