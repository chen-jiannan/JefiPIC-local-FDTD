"""Use P55EG's shared face-J cache on P55EC's physical online queries."""

from time import perf_counter, time_ns

import numpy as np

from cache_build import build_cache
from cache_eval import sum_cached_tiles
from cache_index import CacheIndexUnavailable, LatticeIndex
from ea_tiled_query import BATCH, THREADS, sum_tiles, work_mask
from kit import QualityError


SCOPES = ('WALL_EVEN', 'WALL_ODD', 'CIC')
N_CIC_CANDIDATES = 8000


def _memory(cp):
    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    return {'device_free_bytes': int(free), 'device_total_bytes': int(total),
            'CuPy_used_bytes': int(pool.used_bytes()), 'CuPy_reserved_bytes': int(pool.total_bytes())}


def _query(operator, index, cache, points, lattice, tick, available, guard):
    """Keep the original EA tile mask, rho and readback, with a cached face-J dispatch."""
    cp = operator.cp
    time = tick*operator.dt
    output = cp.zeros((len(points), 6), dtype=cp.float64)
    # One synchronous copy returns both the unchanged unavailable/singular
    # flags and the new per-direction fallback counts.
    flags = cp.zeros((7, 2), dtype=cp.int64)
    counts = np.zeros((4, 2), dtype=np.int64)
    rho_scale = np.prod(operator.spacing)/(4*np.pi)
    face_scales = operator.spacing/(4*np.pi)
    for layout, (tiles, bounds, geom) in enumerate(operator.tables):
        if not len(tiles):
            continue
        axis = layout - 1
        for first in range(0, len(points), BATCH):
            guard()
            batch = points[first:first+BATCH]
            pairs = len(batch)*len(tiles)
            mask = cp.empty(pairs, dtype=cp.bool_)
            work_mask[(pairs+255)//256, 256](batch, bounds, time, mask)
            chosen = cp.flatnonzero(mask)
            counts[layout] += pairs, chosen.size
            if not chosen.size:
                continue
            values = cp.zeros((len(batch), 3), dtype=cp.float64)
            source = (operator.history[layout], operator.first[layout], operator.last[layout],
                      tiles, chosen, batch, *geom, axis, time, operator.dt)
            target = output[first:first+len(batch)]
            if axis < 0:
                sum_tiles[chosen.size, THREADS](*source, available, values, flags[layout])
                target[:, :3] += rho_scale*values
            else:
                sum_cached_tiles[chosen.size, THREADS](
                    *source, tick, available, index.source_lattice[axis], lattice[first:first+BATCH],
                    index.key_map[axis], cache['offsets'], cache['first_shell'], cache['weights'],
                    cache['safe'], values, flags[layout], flags[axis+4, :1])
                scale = face_scales[axis]
                target[:, axis] += scale*values[:, 0]
                target[:, 3+(axis+1)%3] += scale*values[:, 1]
                target[:, 3+(axis+2)%3] += scale*values[:, 2]
    state = cp.asnumpy(flags)
    if np.any(state[:4]):
        raise QualityError(f'Cached G4 unavailable stencil or singular geometry at tick {tick}, '
                           f'available {available}: {state[:4].tolist()}')
    answer = cp.asnumpy(output)
    if not np.isfinite(answer).all():
        raise QualityError(f'Nonfinite cached G4 field at tick {tick}')
    return answer, counts, state[4:, 0].copy()


def _parity(candidate, original):
    """P55EG's mixed pointwise guard on normalized six-component fields."""
    diff = np.abs(candidate-original)
    atol, rtol = 1.e-10, 2.e-6
    ratios = diff/(atol + rtol*np.abs(original))
    return dict(passed=bool(np.all(ratios <= 1.)), nonzero=bool(np.any(original != 0.)),
                max_abs_by_component=np.max(diff, axis=0),
                max_mixed_ratio_by_component=np.max(ratios, axis=0), atol=atol, rtol=rtol)


class CachedIncident:
    """Register fixed geometry once and use only original active CIC IDs at each push."""

    def __init__(self, base, cfg, xyz_np, guard):
        self.base, self.cp = base, base.cp
        shape = tuple(cfg['jefi_source_shape'])
        h = cfg['jefi_source_h_norm']
        left = np.asarray(cfg['jefi_source_left_norm'])
        self.total_nodes = int(np.prod(shape))
        self.wall_rows = len(xyz_np)
        if (self.total_nodes != N_CIC_CANDIDATES or self.wall_rows != 9702
                or cfg['timefactor'] != 4 or cfg['steps'] != 778
                or base.h != h or base.dt != cfg['dt_norm']/cfg['timefactor']):
            raise QualityError('Original D072 geometry or fine clock changed before cache registration')
        self.min_wall_gap = float(left[2]-np.max(xyz_np[:, 2]))
        self.min_cic_gap = .5*h
        if min(self.min_wall_gap, self.min_cic_gap) <= 2*base.dt:
            raise QualityError('D072 wall/CIC interpolation lacks an original causal margin')
        self.checks = []
        self.calls = []
        self.prefix_passed = False
        stream = self.cp.cuda.get_current_stream()
        if stream.ptr != self.cp.cuda.Stream.null.ptr:
            raise QualityError('D072 P55EG cache requires the original default CUDA stream')
        guard()
        stream.synchronize()
        before = _memory(self.cp)
        started = perf_counter()
        start_us = time_ns()//1000
        grid = {'shape': shape, 'left_boundary': left, 'spacing': (h,)*3}
        try:
            self.index = LatticeIndex(self.cp, grid, xyz_np, np.arange(self.total_nodes, dtype=np.int64),
                                      cfg['local_h_norm']/4)
        except CacheIndexUnavailable as exc:
            raise QualityError(f'Cannot register original D072 geometry: {exc}') from exc
        stream.synchronize()
        lattice_wall = perf_counter()-started
        self.table = build_cache(self.cp, self.index.offsets_nv, h, base.dt, guard)
        stream.synchronize()
        self.build = dict(start_us=start_us, stop_us=time_ns()//1000, total_wall_s=perf_counter()-started,
                          lattice_index_wall_s=lattice_wall, lattice_index=self.index.statistics,
                          table=self.table['stats'], memory_before=before, memory_after=_memory(self.cp))
        if self.index.statistics['registered_CIC_union_count'] != self.total_nodes:
            raise QualityError('One or more original CIC candidate IDs were left outside registration')
        print(f'P55EH G4 cache registered {self.total_nodes} possible CIC nodes and {self.wall_rows} wall rows '
              f'in {self.build["total_wall_s"]:.3f} s', flush=True)

    def evaluate_wall(self, points, tick, guard, verify=False):
        if len(points) != self.wall_rows or tick % 4 not in (0, 2):
            raise QualityError('Unexpected complete-wall observation layout or clock')
        odd = tick % 4 == 2
        if tick + (2 if odd else 0) != self.base.ready:
            raise QualityError('Online wall did not observe the original odd/even committed-prefix schedule')
        scope = 'WALL_ODD' if odd else 'WALL_EVEN'
        return self._call(scope, points, self.index.wall_lattice, tick, guard, verify)

    def evaluate_cic(self, points, ids, tick, guard, verify=False):
        if (tick % 4 or tick != self.base.ready or ids.ndim != 1 or ids.dtype.kind not in 'iu'
                or not 0 < len(ids) <= self.total_nodes or len(points) != len(ids)):
            raise QualityError('Unexpected exact online CIC read IDs or clock')
        # Frozen live_mask provides sorted unique global node IDs in [0, N);
        # indexing here never remaps, expands or truncates the actual read set.
        return self._call('CIC', points, self.index.cic_lattice[ids], tick, guard, verify)

    def _call(self, scope, points, lattice, tick, guard, verify):
        ready = self.base.ready
        available = min(tick, ready)
        if (int(tick) != tick or not 0 <= available <= ready or self.base.solver.last_tick != ready
                or points.shape != lattice.shape or points.ndim != 2 or points.shape[1] != 3
                or points.dtype != self.cp.float64 or lattice.dtype != self.cp.int32):
            raise QualityError('Unregistered online geometry or invalid committed source clock')
        started = perf_counter()
        answer, counts, uncached = _query(self.base.query, self.index, self.table, points, lattice,
                                          tick, available, guard)
        query_wall = perf_counter()-started
        self.base.counts += counts
        self.calls.append((scope, tick, len(points), query_wall, uncached.tolist(), self.prefix_passed))
        if verify:
            self._verify(scope, points, tick, ready, available, guard, answer, query_wall, uncached)
        return answer

    def _verify(self, scope, points, tick, ready, available, guard, answer, wall, uncached):
        before = time_ns()//1000
        started = perf_counter()
        original, _ = self.base.query.evaluate(points, tick, available, guard)
        original_wall = perf_counter()-started
        after = time_ns()//1000
        # Observe precommitted rows beyond the odd update as a separate
        # diagnostic only. Neither old nor cached field receives these rows.
        ahead = []
        if ready > available:
            ahead = [int(self.cp.count_nonzero(h[available+1:ready+1]).item()) for h in self.base.history]
        result = _parity(answer, original)
        gap = self.min_cic_gap if scope == 'CIC' else self.min_wall_gap
        first_shell = int(np.floor(gap/self.base.dt))+1
        latest = tick-first_shell+2
        result.update(scope=scope, fine_tick=tick, ready_tick=ready, available_tick=available,
                      points=len(points), future_nonzero_counts=ahead,
                      original_wall_s=original_wall, cached_wall_s=wall,
                      uncached_fallback_pairs_by_axis=uncached.tolist(),
                      latest_cached_history_row_upper_bound=latest if latest >= 0 else None,
                      original_start_us=before, original_stop_us=after)
        self.checks.append(result)
        if not result['passed'] or latest > available:
            raise QualityError(f'Online cached G4 parity/causal check failed at {scope} tick {tick}: {result}')

    def mark_prefix_passed(self):
        """Exclude the explicit double-evaluation prefix from steady statistics."""
        self.prefix_passed = True

    def report(self):
        totals = {}
        for scope in SCOPES:
            rows = [x for x in self.calls if x[0] == scope]
            steady = [r for r in rows if r[-1]]
            counts = np.sum([r[4] for r in rows], axis=0, dtype=np.int64) if rows else np.zeros(3, np.int64)
            values = [x[3] for x in steady]
            totals[scope] = dict(calls=len(rows), steady_calls=len(steady),
                                 first_query_wall_s=rows[0][3] if rows else None,
                                 total_candidate_query_wall_s=sum(x[3] for x in rows),
                                 steady_query_wall_s=sum(values),
                                 median_steady_query_wall_s=float(np.median(values)) if values else None,
                                 total_fallback_pairs_Jx_Jy_Jz=counts)
        return dict(build=self.build, prefix_gate_passed=self.prefix_passed,
                    registered_CIC_candidates=self.total_nodes, same_history_checks=self.checks,
                    original_reference_overhead_wall_s=sum(q['original_wall_s'] for q in self.checks),
                    query_scope='Synchronized through original FP64 host field readback, excluding caller upload; '
                                'includes original exact screening, rho and prior-kernel fallback.',
                    summary_by_scope=totals, query_record_columns=('scope', 'fine_tick', 'point_count',
                        'cached_wall_s', 'fallback_pairs_Jx_Jy_Jz', 'after_prefix_gate'), query_records=self.calls)
