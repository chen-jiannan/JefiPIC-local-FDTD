"""Inject certified D072 wall queries into the frozen P55EH PEC loop."""

from time import perf_counter, time_ns

import numpy as np

from eh_incident import CachedIncident as EHCachedIncident
from eh_incident import _memory, _parity
from ei_taps import build_folded_table
from ej_dispatch import physical_query
from ej_stable import build_stable_cache
from kit import QualityError


class StableWallIncident(EHCachedIncident):
    """Reuse P55EJ stable CIC and refold the newly stable wall table."""

    def __init__(self, base, cfg, xyz, guard, *, mode, boundary_plan_sha256):
        super().__init__(base, cfg, xyz, guard)
        started = perf_counter()
        self.table, repaired = build_stable_cache(self.cp, self.index, self.table, base.h, base.dt, guard)
        if not repaired['patched_template_count']:
            raise QualityError('Stable wall construction did not reproduce any repaired template online')
        self.wall_folded, folded = build_folded_table(self.cp, self.table, guard)
        self.cp.cuda.Stream.null.synchronize()
        self.build.update(total_wall_s=self.build['total_wall_s']+perf_counter()-started,
                          stop_us=time_ns()//1000, stable_CIC_and_wall=repaired, folded_wall=folded,
                          memory_after=_memory(self.cp))
        self.mode = mode
        self.boundary_plan_sha256 = boundary_plan_sha256
        self.demand = None

    def bind_boundary(self, extractor):
        from ek_tangent import BoundaryDemand

        started = perf_counter()
        self.demand = BoundaryDemand(self.cp, extractor)
        plan = self.demand.report()
        if len(self.demand.required_E)!=self.wall_rows or self.demand.sha256!=self.boundary_plan_sha256:
            raise QualityError('Live PEC boundary plan differs from the verified benchmark plan')
        self.build.update(boundary_plan=plan,boundary_plan_wall_s=perf_counter()-started,
                          memory_after=_memory(self.cp))

    def _call(self, scope, points, lattice, tick, guard, verify):
        ready = self.base.ready
        available = min(tick, ready)
        if (int(tick)!=tick or not 0<=available<=ready or self.base.solver.last_tick!=ready
                or points.shape!=lattice.shape or points.ndim!=2 or points.shape[1]!=3
                or points.dtype!=self.cp.float64 or lattice.dtype!=self.cp.int32 or self.demand is None):
            raise QualityError('Invalid original committed source clock or live PEC geometry')
        cic = scope=='CIC'
        masked = scope=='WALL_ODD' and self.mode=='TANGENT'
        started = perf_counter()
        if masked:
            from ek_tangent import query_tangent

            answer, counts, uncached = query_tangent(self.base.query,self.index,self.table,points,lattice,
                                                      tick,available,guard,self.demand,folded=self.wall_folded)
        else:
            answer, counts, uncached = physical_query(self.base.query,self.index,self.table,points,lattice,
                                                       tick,available,guard,folded=None if cic else self.wall_folded)
        wall = perf_counter()-started
        self.base.counts += counts
        self.calls.append((scope,tick,len(points),wall,uncached.tolist(),self.prefix_passed))
        if verify:
            if masked:
                self._verify_tangent(scope,points,tick,ready,available,guard,answer,wall,uncached)
            else:
                self._verify(scope,points,tick,ready,available,guard,answer,wall,uncached)
        return answer

    def _verify_tangent(self, scope, points, tick, ready, available, guard, answer, wall, uncached):
        start_us = time_ns()//1000
        started = perf_counter()
        original,_ = self.base.query.evaluate(points,tick,available,guard)
        original_wall = perf_counter()-started
        stop_us = time_ns()//1000
        ahead = [int(self.cp.count_nonzero(h[available+1:ready+1]).item()) for h in self.base.history]
        # Keep the prefix receipt's shape. Only measured required E entries
        # supply candidate values; the remaining entries are outside this arm.
        checked = original.copy()
        np.copyto(checked[:,:3],answer[:,:3],where=self.demand.required_E)
        result = _parity(checked,original)
        consumed = self.demand.compare(answer,original)
        first_shell = int(np.floor(self.min_wall_gap/self.base.dt))+1
        latest = tick-first_shell+2
        result.update(passed=result['passed'] and consumed['passed'] and latest<=available,
                      scope=scope, fine_tick=tick, ready_tick=ready, available_tick=available,
                      points=len(points), future_nonzero_counts=ahead,
                      original_wall_s=original_wall, cached_wall_s=wall,
                      uncached_fallback_pairs_by_axis=uncached.tolist(),
                      latest_cached_history_row_upper_bound=latest if latest>=0 else None,
                      original_start_us=start_us, original_stop_us=stop_us,
                      comparison_scope='REQUIRED_E_AND_ACTUAL_YEE_TARGETS', boundary_comparison=consumed)
        self.checks.append(result)
        if not result['passed']:
            raise QualityError(f'Live odd-wall boundary or causal comparison failed at fine tick {tick}: {result}')

    def report(self):
        record = super().report()
        record['active_dispatch'] = {'CIC':'P55EJ_STABLE_BLOCK_COUNT',
                                     'WALL_EVEN':'P55EK_STABLE_FOLDED_SIX_COMPONENTS',
                                     'WALL_ODD':('P55EK_STABLE_FOLDED_YEE_TANGENT_E'
                                                 if self.mode=='TANGENT' else 'P55EK_STABLE_FOLDED_SIX_COMPONENTS')}
        return record


def run(cfg, initial, near, guard, *, mode, boundary_plan_sha256, checkpoint=None):
    """Use the geometry that the real PEC update actually consumes."""
    import eh_incident
    import eh_online

    if mode not in ('STABLE','TANGENT'):
        raise ValueError('Expected one wall route selected by the microbenchmark')
    original_incident,original_sigma = eh_incident.CachedIncident,eh_online.OnlineSigma
    cached = None

    def make_incident(base, config, xyz, resource_guard):
        nonlocal cached
        cached = StableWallIncident(base,config,xyz,resource_guard,mode=mode,
                                    boundary_plan_sha256=boundary_plan_sha256)
        return cached

    class BoundSigma(original_sigma):
        def build_surface(self, cp, case, geometry):
            extractor = super().build_surface(cp,case,geometry)
            if cached is None:
                raise QualityError('PEC boundary initialized before the incident cache')
            cached.bind_boundary(extractor)
            return extractor

    eh_incident.CachedIncident = make_incident
    eh_online.OnlineSigma = BoundSigma
    try:
        return eh_online.run(cfg,initial,near,'PEC',guard,checkpoint=checkpoint)
    finally:
        eh_online.OnlineSigma = original_sigma
        eh_incident.CachedIncident = original_incident
