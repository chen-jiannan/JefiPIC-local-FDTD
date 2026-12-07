"""Hold the original mutable TF4 surface source on its fixed shell indices."""

from hashlib import sha256
from math import prod
from time import perf_counter

import numpy as np


class CompactSurfaceHistory:
    """Store the refined source rows consumed by the scattered-field query.

    The two intervals written per advance are disjoint. The earlier interval
    receives its finalized right endpoint, then a new held interval extends
    through the observation clock. The caller audits causal separation before
    querying, just as it does for MutableRetardedJefimenko.
    """

    def __init__(self, cp, source_spec, coarse_dt, factor, history_coarse):
        if factor != 4 or not np.isfinite(coarse_dt) or coarse_dt <= 0:
            raise ValueError("Compact online surface history requires a positive TF4 clock")
        self.cp = cp
        self.shape = tuple(map(int, source_spec["shape"]))
        if len(self.shape) != 3 or min(self.shape) < 3:
            raise ValueError("Expected a three-dimensional closed source shell")
        self.factor = int(factor)
        self.dt = float(coarse_dt) / self.factor
        self.history_len = max(32, int(history_coarse) * self.factor + 8)
        shell = np.ones(self.shape, dtype=bool)
        shell[1:-1, 1:-1, 1:-1] = False
        self.source_indices_host = np.flatnonzero(shell).astype(np.int32)
        self.source_indices_host.flags.writeable = False
        self.source_indices = cp.asarray(self.source_indices_host)
        self.history = tuple(cp.zeros((self.history_len, len(self.source_indices_host)), dtype=cp.float64)
                             for _ in range(4))
        # The frozen owner pushes one initial all-zero row at absolute tick 0.
        self.fine_tick = 1
        self._advances = 0
        self._previous = None
        self._publication_wall_s = 0.0

    @property
    def time_tick(self):
        return self.fine_tick

    def _store(self, first_tick, rows):
        """Stage all four components together, then scatter into the ring."""
        gpu_rows = self.cp.asarray(rows)
        start = first_tick % self.history_len
        first_count = min(len(rows), self.history_len - start)
        for component, history in enumerate(self.history):
            history[start:start + first_count] = gpu_rows[:first_count, component, :]
            if first_count < len(rows):
                history[:len(rows) - first_count] = gpu_rows[first_count:, component, :]

    def advance_with_finalized(self, final_rho, final_J):
        started = perf_counter()
        rho = np.asarray(final_rho, dtype=np.float64)
        current = np.asarray(final_J, dtype=np.float64)
        if rho.shape != self.shape or current.shape != (*self.shape, 3):
            raise ValueError("Mapper output differs from the registered source layout")
        interior = np.s_[1:-1, 1:-1, 1:-1]
        if np.any(rho[interior]) or np.any(current[interior]):
            raise ValueError("A compacted-away source cell is not exactly zero")

        indices = self.source_indices_host
        cur = np.empty((4, len(indices)), dtype=np.float64)
        cur[0] = rho.reshape(-1)[indices]
        cur[1:] = current.reshape(-1, 3)[indices].T
        if not np.isfinite(cur).all():
            raise ValueError("Nonfinite surface history sample")

        overwrite_count = self.factor if self._previous is not None else 0
        rows = np.empty((overwrite_count + self.factor, *cur.shape), dtype=np.float64)
        for row in range(overwrite_count):
            a = (row + 1) / float(self.factor)
            rows[row] = (1 - a) * self._previous + a * cur
        rows[overwrite_count:] = cur
        self._store(self.fine_tick - overwrite_count, rows)
        self._previous = cur
        self.fine_tick += self.factor
        self._advances += 1
        self._publication_wall_s += perf_counter() - started

    def report(self):
        """Return exact array sizes and publication counters without a copy."""
        source_count = prod(self.shape)
        compact_count = len(self.source_indices_host)
        return {
            "source_shape": list(self.shape),
            "dense_source_points": source_count,
            "compact_source_points": compact_count,
            "exact_zero_interior_points": source_count - compact_count,
            "all_published_rows_verified_zero_interior": True,
            "source_index_sha256": sha256(self.source_indices_host.astype("<i4", copy=False).tobytes()).hexdigest(),
            "fine_history_slots": self.history_len,
            "fine_ticks_written_including_initial": self.fine_tick,
            "published_finalized_frames": self._advances,
            "last_finalized_fine_tick": max(0, (self._advances - 1) * self.factor),
            "compact_history_bytes": int(sum(component.nbytes for component in self.history)),
            "source_index_bytes": int(self.source_indices.nbytes),
            "dense_equivalent_history_bytes": 4 * self.history_len * source_count * np.dtype(np.float64).itemsize,
            "history_publication_host_wall_s": self._publication_wall_s,
            "history_publication_timing_includes": "interior audit, TF4 arithmetic and update submission",
        }
