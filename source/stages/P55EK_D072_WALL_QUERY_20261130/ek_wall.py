"""Frozen D072 wall geometry, folded tables and Yee writeback comparison."""

from time import perf_counter, time_ns

import numpy as np


def make_wall_geometry(cp, cfg):
    """Recreate the P55EH geometry and inherited GpuSurface boundary without stepping Yee."""
    from gpu_surface import GpuSurface
    from jefi_model import HOST, geometry
    from jefipic_local_fdtd.case import SurfaceCase, build_local_geometry, validate_geometry
    from kit import QualityError

    step = float(cfg['dt_norm']) / 2.
    fine_cfg = {**cfg, 'local_h_norm': cfg['local_h_norm'] / 2.}
    xyz, normals, area, face_shapes, offsets, _, surface = geometry(fine_cfg)
    times = np.arange(2 * cfg['steps'] + 1) * step
    # Same metadata and zero-stride placeholder as P55EH. This constructs the
    # original extractor but does not allocate a retained incident history.
    payload = np.broadcast_to(0., (len(times), len(xyz), 6))
    face_ids = np.repeat(np.arange(6), np.diff(offsets))
    case = SurfaceCase(HOST, times, payload, None, xyz, normals, face_ids, area,
                       face_shapes, offsets, {'source5_spec': surface})
    geom = build_local_geometry(case, 2 * cfg['local_pml_cells'], 2 * cfg['local_guard_cells'])
    geom_report = validate_geometry(case, geom)
    # ScalarFusedSurface used online inherits this method and boundary plan.
    extractor = GpuSurface(cp, case, geom)
    if int(extractor.count) != len(xyz):
        raise QualityError('Frozen Yee boundary and wall coordinate row count differ')
    return dict(xyz=xyz, offsets=offsets, extractor=extractor,
                e_shapes=extractor.e_shapes, geometry_report=geom_report)


def fold_stable_wall(cp, stable_table, guard):
    """Compute coefficients from the chosen table, including its repaired rows."""
    from ei_taps import build_folded_table

    return build_folded_table(cp, stable_table, guard)


def make_wall_tables(cp, live, cfg, xyz, guard):
    """Construct both query tables on the same original CIC/wall lattice."""
    from eh_incident import CachedIncident, _memory
    from ej_stable import build_stable_cache

    def measure_builder(fn, *args):
        start_us = time_ns() // 1000
        start = perf_counter()
        value, stats = fn(*args)
        cp.cuda.Stream.null.synchronize()
        return value, dict(details=stats, start_us=start_us, stop_us=time_ns() // 1000,
                           wall_s=perf_counter()-start)

    guard()
    cp.cuda.Stream.null.synchronize()
    before = _memory(cp)
    base = CachedIncident(live, cfg, xyz, guard)
    old_fold, old_stats = measure_builder(fold_stable_wall, cp, base.table, guard)
    stable, repair_stats = measure_builder(build_stable_cache, cp, base.index, base.table,
                                           live.h, live.dt, guard)
    # Never alias the old folded weights to a changed table: those rows used
    # the old unsafe-template storage. Rebuild after the repair is complete.
    if stable is base.table:
        stable_fold = old_fold
        folded_stats = dict(reused_unchanged_original=True, wall_s=0.)
    else:
        stable_fold, folded_stats = measure_builder(fold_stable_wall, cp, stable, guard)
    report = dict(original_cache=base.build, original_wall_fold=old_stats,
                  stable_cache=repair_stats, stable_wall_fold=folded_stats,
                  memory_before=before, memory_after=_memory(cp))
    return dict(index=base.index, old=base.table, stable=stable, old_folded=old_fold,
                stable_folded=stable_fold, report=report)


def query_full(live, index, table, folded, points, tick, available, guard, *, round_trip=True):
    """Time the P55EJ physical full query with the caller upload included by default."""
    from ej_dispatch import physical_query
    from kit import QualityError

    cp = live.cp
    if (tick % 4 not in (0, 2) or available != min(tick, live.ready) or tick != available
            or live.solver.last_tick != live.ready or live.ready != tick + (tick % 4)
            or len(index.wall_lattice) != len(points)):
        raise QualityError('D072 six-face query must use its original wall rows and committed clock')
    cp.cuda.Stream.null.synchronize()
    start = perf_counter()
    answer, counts, fallback = physical_query(live.query, index, table, points, index.wall_lattice,
                                               tick, available, guard, folded=folded)
    if round_trip:
        device_answer = cp.asarray(answer)
    cp.cuda.Stream.null.synchronize()
    return answer, dict(wall_s=perf_counter()-start, tile_counts=counts.tolist(),
                        fallback_pairs_Jx_Jy_Jz=fallback.tolist(),
                        device_to_host_bytes=int(answer.nbytes),
                        host_to_device_bytes=int(device_answer.nbytes) if round_trip else 0)


def boundary_parity(extractor, full, candidate):
    """Run the real Yee boundary writer on identical scratch E arrays for both arms."""
    from kit import QualityError

    cp = extractor.cp
    expected_shape = (int(extractor.count), 6)
    if any(a.shape != expected_shape or a.dtype != np.float64 or not np.isfinite(a).all()
           for a in (full, candidate)):
        raise QualityError('Boundary proof requires two finite FP64 incident buffers')
    atol, rtol = 1.e-10, 2.e-6
    residuals = []
    targets = []
    for incident in (full, candidate):
        fields = tuple(cp.full(shape, .125 * (c + 1), dtype=cp.float64)
                       for c, shape in enumerate(extractor.e_shapes))
        residual = extractor.apply_boundary(fields, cp.asarray(incident))
        residuals.append(float(cp.asnumpy(residual)))
        targets.append(tuple(cp.asnumpy(field.reshape(-1)[plan.field_indices])
                             for field, plan in zip(fields, extractor.boundary)))

    statistics = {}
    for component, plan, ref, measured in zip('xyz', extractor.boundary, *targets):
        shared = cp.asnumpy(plan.shared).astype(bool, copy=False)
        err = np.abs(measured - ref)
        ratio = err / (atol + rtol * np.abs(ref))
        statistics[component] = dict(target_count=len(ratio), shared_target_count=int(shared.sum()),
                                      max_abs_error=float(np.max(err, initial=0.)),
                                      max_mixed_ratio=float(np.max(ratio, initial=0.)),
                                      max_shared_mixed_ratio=float(np.max(ratio[shared], initial=0.)),
                                      passed=bool(np.all(np.isfinite(ratio) & (ratio <= 1.))))
    return dict(passed=bool(np.isfinite(residuals).all() and np.max(residuals) <= 1.e-14
                            and all(row['passed'] for row in statistics.values())),
                atol=atol, rtol=rtol, original_boundary_residual=residuals[0],
                candidate_boundary_residual=residuals[1], components=statistics,
                scope='Frozen GpuSurface.apply_boundary on identical initial arrays; both shared-face inputs retained.')
