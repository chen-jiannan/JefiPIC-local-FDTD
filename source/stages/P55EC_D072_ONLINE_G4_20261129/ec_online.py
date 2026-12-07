"""D072 online PEC or FREE with the same natural-clock uniform G4 incident operator."""

import sys
from time import perf_counter

import numpy as np

from case_contract import C, EPS0, drive
from compact_kernel import launch_compact
from ec_incident import OnlineIncident, identify_patch
from gpu_mapper import DeviceSurfaceHistory
from gpu_yee import GpuYee
from jefi_device_mapper_run import HOST, SURFACE_CHARGE_COLUMNS, SurfaceChargeAudit
from jefi_device_mapper_run import causal_distances, geometry, grid, live_mask, load_frozen
from online_sigma import OnlineSigma
from scatter_reduce_kernel import launch_compact_reduce


def run(cfg, initial, near, branch, guard):
    started = perf_counter()
    (cp, _, em, transport, local_solver, mapper, surface_case,
     local_geometry, validate_geometry, settings) = load_frozen()
    cc, sj, common, cic = (sys.modules[name] for name in (
        'p55bk_deposit', 'p55bk_staggered', 'p55bk_v035', 'v036_realtime_cic_audit'))
    pec = branch == 'PEC'
    steps, factor = cfg['steps'], cfg['timefactor']
    L, E0, dt = cfg['length_scale_m'], cfg['field_scale_V_m'], cfg['dt_norm']
    h, dtf = cfg['jefi_source_h_norm'], dt/factor
    shape = tuple(cfg['jefi_source_shape'])
    left = np.asarray(cfg['jefi_source_left_norm'])
    physical_far = np.asarray(cfg['probes_m'])
    causal = causal_distances(cfg, physical_far[0])
    crop = grid(shape, h, left)
    nodes = int(np.prod(shape))
    all_nodes = cp.asarray(left + h*(np.indices(shape).reshape(3, -1).T + .5))
    lo = cp.asarray(left)
    hi = lo + h*cp.asarray(shape)
    if factor != 4 or steps != 778 or not 0. < 2*dtf < h/2:
        raise ValueError('Unexpected D072 TF4 or particle-lattice spacing')

    probes = np.concatenate((physical_far, near))/L
    p3 = identify_patch(probes[-1], shape, left, h, dtf)
    if p3 is None or p3[0] != 5323 or any(identify_patch(p, shape, left, h, dtf) for p in probes[:-1]):
        raise ValueError('Unexpected D072 near/far probe patch geometry')
    box = np.asarray(cfg['box_m'])/L
    for point in probes:
        if np.linalg.norm(np.maximum(np.maximum(box[0]-point, point-box[1]), 0.)) <= 2*dt:
            raise ValueError('Passive scatter probe too close for original TF4 provisional-history guard')
    probe_specs = [grid((1, 1, 1), h, point-h/2) for point in probes]
    regular_near = cp.asarray(probes[1:3])
    coplanar = cp.asarray(probes[3:4])
    far = cp.asarray(probes[:1])

    weight, count = cfg['macro_weight'], cfg['particles_per_species']
    charges = weight*cfg['charge_C']*np.array([-1., 1.])
    masses = weight*np.array([cfg['electron_mass_kg'], cfg['ion_mass_kg']])
    charge_norm = charges/(EPS0*E0*L**2)
    zero, dx = np.zeros_like(initial), h*L
    pic = transport({0: initial, 1: initial}, {0: zero, 1: zero}, {0: zero, 1: zero},
                    cfg['dt_s'], charges, np.ones(2), masses, *(left*L), *shape,
                    dx, dx, dx, 0., 0., C, [False]*3, [False]*3)
    for s in range(2):
        if len(pic.pos[s]) != count or not bool(cp.all(pic.pos[s] == cp.asarray(initial)).item()) or bool(cp.any(pic.u[s]).item()):
            raise ValueError('PIC constructor changed the original shared rest state')
    positions = [pic.pos[s]/L for s in range(2)]
    solver = sj.StaggeredJefimenkoV61(cp, em, crop, crop, dtf, max(32, factor*(steps+2)+8))
    rho, jx, jy, jz = cc.deposit_initial_rho_gpu(cp, positions, charge_norm, crop, dtf)
    solver.store_tick(0, rho, jx, jy, jz)
    query = OnlineIncident(cp, solver, crop, dtf, steps, p3)
    audit = common.ContinuityAudit()
    sigma = OnlineSigma() if pec else None
    local_updates = 0

    if pec:
        fine_cfg = {**cfg, 'local_h_norm': cfg['local_h_norm']/2}
        xyz, normals, area, face_shapes, offsets, _, surface = geometry(fine_cfg)
        wall_points = cp.asarray(xyz)
        if float(causal['incident_to_surface_m'])/L <= dtf:
            raise ValueError('PEC source margin is too small for interpolation')
        times = np.arange(2*steps+1)*(dt/2)
        payload = np.broadcast_to(0., (len(times), len(xyz), 6))
        case = surface_case(HOST, times, payload, None, xyz, normals,
                            np.repeat(np.arange(6), np.diff(offsets)), area, face_shapes, offsets,
                            {'source5_spec': surface})
        geom = local_geometry(case, 2*cfg['local_pml_cells'], 2*cfg['local_guard_cells'])
        geom_report = validate_geometry(case, geom)
        local = GpuYee(cp, local_solver(HOST, case, geom, settings(cfl=cfg['local_cfl'])))
        surface_audit = SurfaceChargeAudit(cp, case, geom, steps, L, E0, cfg['box_m'],
                                           extractor_factory=sigma.build_surface)
        owner = DeviceSurfaceHistory(cp, surface, dt, factor, steps+2,
                                     mapper(case.area_weight, case.face_shapes, case.face_offsets,
                                            surface, case.normal), surface_audit.axial_area_m)
        max_boundary, max_local = cp.asarray(0.), cp.asarray(0.)
        probe_index = cp.zeros(1, dtype=cp.int32)

    def advance_local(k, tick):
        nonlocal local_updates, max_boundary, max_local
        if k != local_updates or tick != 2*k:
            raise RuntimeError('Original local half-step order changed')
        exc = cp.asarray(query.evaluate(wall_points, tick, guard))
        local.step()
        residual = surface_audit.extractor.apply_boundary(local.fields, exc)
        if k % 2:
            surface_audit.finalize(k, local.fields)
            metrics, _ = owner.publish(surface_audit.publication)
            surface_audit.record(metrics)
        elif k < 2*steps:
            surface_audit.capture(k, local.fields, exc)
        max_boundary = cp.maximum(max_boundary, residual)
        for field in local.fields:
            max_local = cp.maximum(max_local, cp.max(cp.abs(field)))
        local_updates += 1

    def scatter_probe(index, tick):
        if not pec:
            return np.zeros(6)
        return cp.asnumpy(launch_compact(owner.history, surface, probe_specs[index], tick,
                                        dtf, owner.source_indices, probe_index))[0]

    far_inc = np.empty((steps+1, 1, 6))
    far_sca = np.empty_like(far_inc)
    near_inc = np.empty((steps, 3, 6))
    near_sca = np.empty_like(near_inc)
    momentum = np.empty((steps, 2, 3))
    peak = np.zeros(steps)
    live = np.empty(steps, dtype=np.int64)
    read = cp.zeros(nodes, dtype=cp.int32)
    bad = cp.zeros(1, dtype=cp.int32)
    push = cp.zeros((nodes, 6), dtype=cp.float64)
    scale = np.asarray([E0]*3 + [E0/C]*3)
    device_scale = cp.asarray(scale)
    min_margin, max_speed = float('inf'), 0.
    guard()
    setup = perf_counter() - started
    loop = perf_counter()
    for n in range(steps+1):
        tick = factor*n
        query.update(tick)
        if pec:
            if n:
                advance_local(2*n-1, tick-2)
            advance_local(2*n, tick)
            if owner.fine_tick != tick+1:
                raise RuntimeError('Original scattered TF4 history clock changed')

        far_inc[n] = query.evaluate(far, tick, guard)
        far_sca[n, 0] = scatter_probe(0, tick)
        if n < len(near_inc):
            near_inc[n, :2] = query.evaluate(regular_near, tick, guard)
            for j in range(3):
                near_sca[n, j] = scatter_probe(j+1, tick)
        if 1 <= n <= len(near_inc):
            near_inc[n-1, 2] = query.delayed_probe(coplanar, tick-factor, guard)
        if n == steps:
            break

        ids = live_mask(cp, cic, pic, read, bad, count)
        live[n] = len(ids)
        direct = cp.asarray(query.evaluate(all_nodes[ids], tick, guard))
        if pec:
            feedback = launch_compact_reduce(owner.history, surface, crop, tick, dtf,
                                             owner.source_indices, ids.astype(cp.int32))
            peak[n] = float(cp.max(cp.abs(feedback)).item())
            if not np.isfinite(peak[n]):
                raise RuntimeError('Nonfinite PEC feedback applied to Boris')
            direct += feedback
        push.fill(0.)
        push[ids] = direct*device_scale
        push[:, 2] += drive(cfg, n*cfg['dt_s'])
        pic.proceed_one_step(*(cp.ascontiguousarray(push[:, i]) for i in range(6)),
                             dx, dx, dx, *shape, 1)
        advanced = [pic.pos[s]/L for s in range(2)]
        for s, coordinates in enumerate(advanced):
            margin = float(cp.minimum(cp.min(coordinates-lo), cp.min(hi-coordinates)).item())
            speed = float(cp.max(cp.linalg.norm(pic.velocity[s], axis=1)).item()/C)
            if len(coordinates) != count or not np.isfinite(margin) or margin <= h or not 0 <= speed < 1.:
                raise RuntimeError('Particle count, source guard or relativistic bound failed')
            min_margin, max_speed = min(min_margin, margin), max(max_speed, speed)
            momentum[n, s] = cp.asnumpy(cp.sum(pic.u[s], axis=0))*masses[s]
        _, _, _, _, rho = common.split_and_deposit(
            cc, cp, [solver], positions, advanced, charge_norm, crop, dtf, factor, tick, rho, audit)
        positions = advanced
        if n == 0 or (n+1) % 25 == 0:
            print(f'P55EC {branch} {n+1}/{steps}, CIC {live[n]}/{nodes}, elapsed {perf_counter()-loop:.1f} s',
                  flush=True)

    cp.cuda.Stream.null.synchronize()
    loop_wall = perf_counter()-loop
    continuity = audit.report()
    if (continuity['samples'] != factor*steps or not continuity['exact_CIC_face_continuity_pass']
            or not continuity['rho_history_roundoff_consistency_pass']):
        raise RuntimeError(f'Original V032 continuity or rho history gate failed: {continuity}')
    nonzero = np.flatnonzero(peak > 0.)
    if pec != bool(len(nonzero)):
        raise RuntimeError('Incorrect presence of nonzero PEC feedback')
    times = np.arange(steps+1)*cfg['dt_s']
    arrays = dict(steps=np.arange(steps+1), field_t_s=times, point_m=physical_far,
                  fields_SI=(far_inc+far_sca)*scale, incident_SI=far_inc*scale, scattered_SI=far_sca*scale,
                  near_t_s=times[:len(near_inc)], near_point_m=near, near_fields_SI=(near_inc+near_sca)*scale,
                  near_incident_SI=near_inc*scale, near_scattered_SI=near_sca*scale,
                  momentum_t_s=(np.arange(steps)+.5)*cfg['dt_s'], momentum_kg_m_s=momentum,
                  counts=np.full((steps+1, 2), count, dtype=np.int64), live_CIC_nodes=live,
                  max_scatter_push_norm=peak)
    diagnostics = dict(continuity=continuity, local_updates=local_updates, surface_frames=0,
                       nonzero_feedback_boris_steps=int(len(nonzero)),
                       first_nonzero_feedback_step_zero_based=int(nonzero[0]) if len(nonzero) else None,
                       min_source_margin_norm=min_margin, max_particle_speed_over_c=max_speed,
                       history_last_committed_tick=solver.last_tick, setup_wall_s=setup, loop_wall_s=loop_wall,
                       tiled_total_and_selected_pairs=query.counts, far_and_PIC_no_uncommitted_rows=True,
                       passive_p3_column=p3[0], passive_p3_clock_buffer_coarse_steps=1,
                       incident_to_PEC_and_far_causal_distances=causal)
    if pec:
        _, half_k = surface_audit.half_k.finish()
        flux = surface_audit.extractor.flux_audit()
        owner_stats = owner.report()
        if (local_updates != 2*steps+1 or surface_audit.count != steps or surface_audit.captured is not None
                or owner_stats['published_finalized_frames'] != steps
                or not flux['pass_flux_gates'] or flux['frames_checked'] != steps):
            raise RuntimeError('Original closed Yee flux, K or TF4 schedule failed')
        if not bool((cp.isfinite(max_boundary) & cp.isfinite(max_local)).item()):
            raise RuntimeError('Nonfinite local field or PEC residual')
        diagnostics.update(local_geometry=geom_report, surface_frames=steps, flux=flux,
                           half_K=half_k, sigma=sigma.finish(steps, flux), TF4=owner_stats,
                           max_boundary_residual=float(max_boundary.item()), max_abs_local_field_norm=float(max_local.item()))
        arrays.update(surface_net_charge_C=surface_audit.charge_C,
                      surface_net_charge_columns=np.asarray(SURFACE_CHARGE_COLUMNS),
                      surface_centered_pz_C_m=surface_audit.pz_C_m,
                      surface_integral_Kz_A_m=surface_audit.integral_Kz_A_m,
                      surface_transfer_gate_ratio=surface_audit.transfer_gate,
                      mapper_defects=surface_audit.mapper_defects)
    if any(not np.isfinite(value).all() for value in arrays.values() if value.dtype.kind == 'f'):
        raise RuntimeError('Nonfinite compact online output')
    guard()
    return arrays, diagnostics
