"""P55DK thin-plate closed loop with the P55EK incident operator.

The advancement and causal audits originate in the pinned P55EH loop. The
observation geometry and regenerated cache are specific to the sealed P55DK
case. Every particle and every live CIC index participates.
"""

import sys
from time import perf_counter, time_ns

import numpy as np

from case_contract import C, EPS0, drive
from compact_kernel import launch_compact
from cache_build import build_cache
from cache_index import LatticeIndex
from ec_incident import OnlineIncident
from eh_incident import _memory
from ei_taps import build_folded_table
from ej_dispatch import physical_query
from ej_stable import build_stable_cache
from ek_online import StableWallIncident
from ek_tangent import BoundaryDemand
from gpu_mapper import DeviceSurfaceHistory
from gpu_yee import GpuYee
from jefi_device_mapper_run import HOST, SURFACE_CHARGE_COLUMNS, SurfaceChargeAudit
from jefi_device_mapper_run import causal_distances, geometry, grid, live_mask, load_frozen
from kit import QualityError
from online_sigma import OnlineSigma
from ea_tiled_query import TiledQuery
from plate_geom import FACE_OFFSETS, SHELL_SITES, check_geometry
from scatter_reduce_kernel import launch_compact_reduce


PREFIX_LAST_STEP = 64
PREFIX_ODD_STEPS = (1, 16, 32, PREFIX_LAST_STEP)
PREFIX_EVEN_STEPS = (0, 16, PREFIX_LAST_STEP)
PREFIX_CIC_STEPS = (0, 16, 32, PREFIX_LAST_STEP)
LIVE_SPOT_STEPS = (256, 599)


class DisjointPassiveIncident(OnlineIncident):
    """Reuse the V032 history updater and native G4 evaluator for vacuum probes."""

    def __init__(self, cp, solver, crop, dt, steps):
        self.cp, self.solver, self.dt = cp, solver, dt
        self.h = crop['spacing'][0]
        self.history = (solver.base.rho_GPU, solver.Jx_face_GPU, solver.Jy_face_GPU, solver.Jz_face_GPU)
        self.sentinel, self.ready = 4*steps+1, -1
        self.first = tuple(cp.full(a.shape[1], self.sentinel, dtype=cp.int16) for a in self.history)
        self.last = tuple(cp.full(a.shape[1], -1, dtype=cp.int16) for a in self.history)
        ids = tuple(np.arange(a.shape[1], dtype=np.int64) for a in self.history)
        self.query = TiledQuery(cp, crop['shape'], np.asarray(crop['left_boundary']), np.asarray(crop['spacing']),
                                self.history, self.first, self.last, ids, dt)
        self.tiles = [tuple((cp.maximum(tiles,0), tiles >= 0, bounds)
                            for tiles,bounds,_ in self.query.tables)]
        self.counts = np.zeros((4, 2), dtype=np.int64)


class PlateCache(StableWallIncident):
    """Build P55EK's cache on the new lattice and demand on the actual PEC gather."""

    def __init__(self, base, cfg, xyz, guard, branch):
        self.base, self.cp = base, base.cp
        self.mode, self.demand = 'TANGENT', None
        self.branch = branch
        shape = tuple(cfg['jefi_source_shape'])
        h, left = cfg['jefi_source_h_norm'], np.asarray(cfg['jefi_source_left_norm'])
        self.total_nodes, self.wall_rows = int(np.prod(shape)), len(xyz)
        self.min_cic_gap = .5*h
        self.min_wall_gap = float(left[2]-xyz[:,2].max())
        if (self.total_nodes != 8000 or self.wall_rows != FACE_OFFSETS[-1]
                or base.h != h or base.dt != cfg['dt_norm']/cfg['timefactor']
                or min(self.min_wall_gap,self.min_cic_gap) <= 2*base.dt):
            raise QualityError('Thin plate cache is missing the registered lattice, clock or causal margin')
        self.checks, self.calls, self.prefix_passed = [], [], False
        stream = self.cp.cuda.get_current_stream()
        if stream.ptr != self.cp.cuda.Stream.null.ptr:
            raise QualityError('P55ET must use the original default CUDA stream')
        guard()
        stream.synchronize()
        before = _memory(self.cp)
        started, start_us = perf_counter(), time_ns()//1000
        source_grid = grid(shape, h, left)
        self.index = LatticeIndex(self.cp, source_grid, xyz, np.arange(self.total_nodes,dtype=np.int64),
                                  cfg['local_h_norm']/4)
        stream.synchronize()
        index_seconds = perf_counter()-started
        self.table = build_cache(self.cp, self.index.offsets_nv, h, base.dt, guard)
        self.table, stable = build_stable_cache(self.cp, self.index, self.table, h, base.dt, guard)
        self.wall_folded, folded = None, None
        if branch == 'PEC':
            self.wall_folded, folded = build_folded_table(self.cp, self.table, guard)
        stream.synchronize()
        if self.index.statistics['registered_CIC_union_count'] != self.total_nodes:
            raise QualityError('Plate cache must register every potential particle CIC observation')
        self.build = dict(start_us=start_us, stop_us=time_ns()//1000, total_wall_s=perf_counter()-started,
                          lattice_index_wall_s=index_seconds, lattice_index=self.index.statistics,
                          table=self.table['stats'], stable_CIC_and_wall=stable, folded_wall=folded,
                          memory_before=before, memory_after=_memory(self.cp))

    def bind_boundary(self, extractor):
        started = perf_counter()
        self.demand = BoundaryDemand(self.cp, extractor)
        if len(self.demand.required_E) != self.wall_rows:
            raise QualityError('Live plate PEC boundary demand does not match the registered wall')
        self.build.update(boundary_plan=self.demand.report(), boundary_plan_wall_s=perf_counter()-started,
                          memory_after=_memory(self.cp))

    def _call(self, scope, points, lattice, tick, guard, verify):
        if self.branch == 'PEC':
            return super()._call(scope, points, lattice, tick, guard, verify)
        # The FREE arm still uses the same stable CIC cache. It has no PEC
        # extractor and must never dispatch a wall read.
        if (scope != 'CIC' or int(tick) != tick or tick != self.base.ready
                or tick != self.base.solver.last_tick or points.shape != lattice.shape
                or points.ndim != 2 or points.shape[1] != 3
                or points.dtype != self.cp.float64 or lattice.dtype != self.cp.int32):
            raise QualityError('Invalid FREE plate CIC geometry or committed history')
        started = perf_counter()
        answer, counts, uncached = physical_query(self.base.query, self.index, self.table, points, lattice,
                                                   tick, tick, guard, folded=None)
        wall = perf_counter()-started
        self.base.counts += counts
        self.calls.append((scope,tick,len(points),wall,uncached.tolist(),self.prefix_passed))
        if verify:
            self._verify(scope,points,tick,tick,tick,guard,answer,wall,uncached)
        return answer

    def report(self):
        result = super().report()
        if self.branch == 'FREE':
            result['active_dispatch'].update(WALL_EVEN='NOT_USED',WALL_ODD='NOT_USED')
        return result


def run(cfg, initial, near, branch, guard, *, checkpoint=None):
    """Run a single branch in place and emit the online prefix receipt.

    Returns the original P55EC compact arrays and audits with additional
    cache setup, prefix, steady and full-loop timing boundaries.
    """
    started = perf_counter()
    (cp, _, em, transport, local_solver, mapper, surface_case,
     local_geometry, validate_geometry, settings) = load_frozen()
    cc, sj, common, cic = (sys.modules[name] for name in (
        'p55bk_deposit', 'p55bk_staggered', 'p55bk_v035', 'v036_realtime_cic_audit'))
    if branch not in ('PEC', 'FREE'):
        raise ValueError(f'Unsupported P55DK branch {branch}')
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
        raise ValueError('Unexpected P55DK TF4 or particle-lattice spacing')

    probes_m, probe_plan = check_geometry(cfg, near)
    near = probes_m[1:]
    probes = probes_m/L
    passive_points = cp.asarray(probes)
    probe_specs = [grid((1, 1, 1), h, point-h/2) for point in probes]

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
    query = DisjointPassiveIncident(cp, solver, crop, dtf, steps)
    fine_cfg = {**cfg, 'local_h_norm': cfg['local_h_norm']/2}
    xyz, normals, area, face_shapes, offsets, _, surface = geometry(fine_cfg)
    if (nodes != 8000 or len(xyz) != FACE_OFFSETS[-1] or tuple(offsets) != FACE_OFFSETS
            or tuple(surface['shape']) != tuple(probe_plan['surface_shape'])):
        raise QualityError('Unexpected P55DK CIC or wall geometry')
    cp.cuda.Stream.null.synchronize()
    cache_started = perf_counter()
    cached = PlateCache(query, cfg, xyz, guard, branch)
    cp.cuda.Stream.null.synchronize()
    cache_setup = perf_counter() - cache_started
    prefix_completed = False
    prefix_loop_wall = None
    proof_cases = {'wall_odd': [], 'wall_even': [], 'cic': []}
    phase_wall = dict.fromkeys(('history_prefix_update', 'wall_incident',
                                'local_fdtd_surface_mapper', 'passive_near_and_far',
                                'cic_enumeration', 'cic_incident',
                                'feedback_and_Boris', 'V032_deposit_history_audit'), 0.)
    steady_started = None
    audit = common.ContinuityAudit()
    sigma = OnlineSigma() if pec else None
    local_updates = 0

    if pec:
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
        cached.bind_boundary(surface_audit.extractor)
        owner = DeviceSurfaceHistory(cp, surface, dt, factor, steps+2,
                                     mapper(case.area_weight, case.face_shapes, case.face_offsets,
                                            surface, case.normal), surface_audit.axial_area_m)
        max_boundary, max_local = cp.asarray(0.), cp.asarray(0.)
        probe_index = cp.zeros(1, dtype=cp.int32)

    def gate_receipt(status, error=None):
        data = dict(status=status, passed=(status=='SAME_HISTORY_PREFIX_PASS'),
                    branch=branch, first_steady_coarse_step=PREFIX_LAST_STEP+1,
                    checks=proof_cases, comparison=cached.report(), error=error)
        if checkpoint is not None:
            checkpoint(data)
        return data

    def guarded_query(kind, points, tick, verify, ids=None):
        # The odd local update runs after publishing the next even coarse
        # position, so ready is two finer ticks ahead of the allowed query.
        try:
            if kind == 'wall_odd' and query.ready != tick+2:
                raise QualityError('Unexpected odd local incident clock')
            if kind == 'cic':
                fields = cached.evaluate_cic(points, ids, tick, guard, verify=verify)
            else:
                fields = cached.evaluate_wall(points, tick, guard, verify=verify)
        except Exception as exc:
            if verify:
                gate_receipt('SAME_HISTORY_QUERY_FAILED', repr(exc))
            raise
        if verify:
            proof_cases[kind].append(dict(fine_tick=tick, committed_fine_tick=query.ready,
                                          available_fine_tick=min(tick,query.ready),
                                          points=len(fields),
                                          nonzero=bool(np.any(fields != 0.))))
        return fields

    def advance_local(k, tick, verify):
        nonlocal local_updates, max_boundary, max_local
        if k != local_updates or tick != 2*k:
            raise RuntimeError('Original local half-step order changed')
        phase = perf_counter()
        kind = 'wall_odd' if k % 2 else 'wall_even'
        exc = cp.asarray(guarded_query(kind, wall_points, tick, verify))
        if steady_started is not None:
            phase_wall['wall_incident'] += perf_counter()-phase
        phase = perf_counter()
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
        if steady_started is not None:
            phase_wall['local_fdtd_surface_mapper'] += perf_counter()-phase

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
    stamp = dict(loop_start_ns=time_ns())
    for n in range(steps+1):
        tick = factor*n
        phase = perf_counter()
        query.update(tick)
        if steady_started is not None:
            phase_wall['history_prefix_update'] += perf_counter()-phase
        if pec:
            if n:
                advance_local(2*n-1, tick-2, n in PREFIX_ODD_STEPS or n in LIVE_SPOT_STEPS)
            advance_local(2*n, tick, n in PREFIX_EVEN_STEPS or n in LIVE_SPOT_STEPS)
            if owner.fine_tick != tick+1:
                raise RuntimeError('Original scattered TF4 history clock changed')

        phase = perf_counter()
        passive = query.evaluate(passive_points, tick, guard)
        far_inc[n, 0] = passive[0]
        far_sca[n, 0] = scatter_probe(0, tick)
        if n < len(near_inc):
            near_inc[n] = passive[1:]
            for j in range(len(near)):
                near_sca[n, j] = scatter_probe(j+1, tick)
        if steady_started is not None:
            phase_wall['passive_near_and_far'] += perf_counter()-phase
        if n == steps:
            break

        phase = perf_counter()
        ids = live_mask(cp, cic, pic, read, bad, count)
        live[n] = len(ids)
        if steady_started is not None:
            phase_wall['cic_enumeration'] += perf_counter()-phase
        phase = perf_counter()
        direct = cp.asarray(guarded_query('cic', all_nodes[ids], tick,
                                          n in PREFIX_CIC_STEPS or n in LIVE_SPOT_STEPS, ids))
        if n == PREFIX_LAST_STEP:
            expected = {
                'cic': [factor*k for k in PREFIX_CIC_STEPS],
                'wall_odd': [factor*k-2 for k in PREFIX_ODD_STEPS] if pec else [],
                'wall_even': [factor*k for k in PREFIX_EVEN_STEPS] if pec else [],
            }
            stamps_ok = all(
                [row['fine_tick'] for row in proof_cases[kind]] == ticks and
                all(row['available_fine_tick'] == row['fine_tick'] and
                    row['committed_fine_tick'] == row['fine_tick'] + (2 if kind == 'wall_odd' else 0)
                    for row in proof_cases[kind])
                for kind, ticks in expected.items())
            same_history = cached.report()['same_history_checks']
            checked_ok = (len(same_history) == sum(map(len,expected.values())) and
                          all(row['passed'] for row in same_history))
            withheld_current = not pec or any(
                row['scope']=='WALL_ODD' and any(row['future_nonzero_counts'][1:])
                for row in same_history)
            nonzero_ok = (any(row['nonzero'] for row in proof_cases['cic']) and
                          (not pec or any(row['nonzero'] for row in proof_cases['wall_odd'])))
            if not (stamps_ok and checked_ok and withheld_current and nonzero_ok):
                issue = ('Prefix lacks verified clocks, nonzero same-history fields '
                         'or an odd-half-step check with withheld nonzero current')
                gate_receipt('SAME_HISTORY_PREFIX_FAILED', issue)
                raise QualityError(issue)
            cached.mark_prefix_passed()
            gate_receipt('SAME_HISTORY_PREFIX_PASS')
            prefix_completed = True
        if steady_started is not None:
            phase_wall['cic_incident'] += perf_counter()-phase
        phase = perf_counter()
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
        if steady_started is not None:
            phase_wall['feedback_and_Boris'] += perf_counter()-phase
        phase = perf_counter()
        _, _, _, _, rho = common.split_and_deposit(
            cc, cp, [solver], positions, advanced, charge_norm, crop, dtf, factor, tick, rho, audit)
        positions = advanced
        if steady_started is not None:
            phase_wall['V032_deposit_history_audit'] += perf_counter()-phase
        if n == PREFIX_LAST_STEP:
            cp.cuda.Stream.null.synchronize()
            prefix_loop_wall = perf_counter()-loop
            steady_started = perf_counter()
            stamp['steady_start_ns'] = time_ns()
        if n == 0 or (n+1) % 25 == 0:
            print(f'P55ET {branch} {n+1}/{steps}, CIC {live[n]}/{nodes}, elapsed {perf_counter()-loop:.1f} s',
                  flush=True)

    cp.cuda.Stream.null.synchronize()
    finished = perf_counter()
    stamp['loop_stop_ns'] = time_ns()
    loop_wall = finished-loop
    if not prefix_completed or steady_started is None:
        raise QualityError('Required live same-history prefix was not completed')
    continuity = audit.report()
    if (continuity['samples'] != factor*steps or not continuity['exact_CIC_face_continuity_pass']
            or not continuity['rho_history_roundoff_consistency_pass']):
        raise QualityError(f'Original V032 continuity or rho history gate failed: {continuity}')
    nonzero = np.flatnonzero(peak > 0.)
    if pec != bool(len(nonzero)):
        raise QualityError('Incorrect presence of nonzero PEC feedback')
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
                       passive_probe_plan=probe_plan, passive_probe_clock_buffer_coarse_steps=0,
                       incident_to_PEC_and_far_causal_distances=causal,
                       precheck=dict(status='SAME_HISTORY_PREFIX_PASS', passed=True, branch=branch,
                                     prefix_last_coarse_step=PREFIX_LAST_STEP,
                                     live_spotcheck_coarse_steps=LIVE_SPOT_STEPS, checks=proof_cases),
                       cache_setup_wall_s=cache_setup, prefix_loop_wall_s=prefix_loop_wall,
                       steady_loop_wall_s=finished-steady_started,
                       steady_phase_wall_s=phase_wall, timing_epochs=stamp,
                       steady_phase_timing_scope='Host enqueue/synchronization spans; the steady loop ends after device sync.',
                       cache_online=cached.report())
    if pec:
        _, half_k = surface_audit.half_k.finish()
        flux = surface_audit.extractor.flux_audit()
        owner_stats = owner.report()
        if (local_updates != 2*steps+1 or surface_audit.count != steps or surface_audit.captured is not None
                or owner_stats['published_finalized_frames'] != steps
                or owner.source_indices.size != SHELL_SITES
                or owner_stats['last_finalized_fine_tick'] != factor*(steps-1)
                or not flux['pass_flux_gates'] or flux['frames_checked'] != steps):
            raise QualityError('Original closed Yee flux, K or TF4 schedule failed')
        if not bool((cp.isfinite(max_boundary) & cp.isfinite(max_local)).item()):
            raise QualityError('Nonfinite local field or PEC residual')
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
        raise QualityError('Nonfinite compact online output')
    guard()
    return arrays, diagnostics
