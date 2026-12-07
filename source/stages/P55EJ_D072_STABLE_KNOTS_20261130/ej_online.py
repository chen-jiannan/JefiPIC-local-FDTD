"""Use stable-knot CIC and folded wall G4 through the frozen P55EH worker."""

from functools import partial
from time import perf_counter, time_ns

from eh_incident import CachedIncident as EHCachedIncident
from eh_incident import _memory
from ei_taps import build_folded_table
from ej_dispatch import physical_query
from ej_stable import build_stable_cache
from kit import QualityError


class StableCICIncident(EHCachedIncident):
    """Inherit the live clocks and actual CIC/wall index checks from P55EH."""

    def __init__(self, base, cfg, xyz_np, guard, *, branch):
        start = perf_counter()
        super().__init__(base, cfg, xyz_np, guard)
        self.cic_table, self.stable_stats = build_stable_cache(self.cp, self.index, self.table,
                                                             base.h, base.dt, guard)
        if branch == 'PEC':
            self.wall_folded, self.folded_stats = build_folded_table(self.cp, self.table, guard)
        else:
            self.wall_folded, self.folded_stats = None, None
        self.cp.cuda.Stream.null.synchronize()
        self.build.update(total_wall_s=perf_counter()-start, stop_us=time_ns()//1000,
                          stable_CIC=self.stable_stats, folded_wall=self.folded_stats,
                          memory_after=_memory(self.cp))

    def _call(self, scope, points, lattice, tick, guard, verify):
        ready = self.base.ready
        available = min(tick, ready)
        if (int(tick) != tick or not 0 <= available <= ready or self.base.solver.last_tick != ready
                or points.shape != lattice.shape or points.ndim != 2 or points.shape[1] != 3
                or points.dtype != self.cp.float64 or lattice.dtype != self.cp.int32):
            raise QualityError('Invalid committed source clock or online geometry')
        cic = scope == 'CIC'
        if not cic and self.wall_folded is None:
            raise QualityError('FREE has no folded PEC-wall dispatch')
        started = perf_counter()
        answer, counts, uncached = physical_query(self.base.query, self.index,
                                                  self.cic_table if cic else self.table,
                                                  points, lattice, tick, available, guard,
                                                  folded=None if cic else self.wall_folded)
        wall = perf_counter()-started
        self.base.counts += counts
        self.calls.append((scope, tick, len(points), wall, uncached.tolist(), self.prefix_passed))
        if verify:
            self._verify(scope, points, tick, ready, available, guard, answer, wall, uncached)
        return answer

    def report(self):
        record = super().report()
        record['active_dispatch'] = {'CIC': 'P55EJ_STABLE_TABLE_WITH_BLOCK_COUNT',
                                     'WALL_EVEN_AND_ODD': ('P55EI_FOLDED_ORIGINAL_TABLE'
                                                           if self.wall_folded is not None else None)}
        return record


def run(cfg, initial, near, branch, guard, *, checkpoint=None):
    """Change the cache injection only. Each branch runs in its own process."""
    import eh_incident
    import eh_online

    original = eh_incident.CachedIncident
    eh_incident.CachedIncident = partial(StableCICIncident, branch=branch)
    try:
        return eh_online.run(cfg, initial, near, branch, guard, checkpoint=checkpoint)
    finally:
        eh_incident.CachedIncident = original
