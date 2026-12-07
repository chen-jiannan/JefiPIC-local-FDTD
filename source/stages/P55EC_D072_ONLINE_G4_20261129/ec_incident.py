"""Use the P55DZ/EA integrand on rows actually committed by the online PIC."""

import math

import numpy as np
from numba import cuda, float64

from dz_face_integrals import clock_segments, has_history
from dz_query import native_shapes
from ea_tiled_query import TiledQuery
from half_clock_device import pair_value


@cuda.jit(device=True)
def disk_interval(history, sid, left, right, time, dt, available, invalid):
    if right <= left:
        return 0.
    _, dj = pair_value(history, sid, 3, .5*(left + right), time, dt, available, invalid)
    return -2.*math.pi*(right - left)*dj


@cuda.jit
def on_patch(history, first, last, sid, u, v, h, time, dt, available, terms, invalid):
    """Mean magnetic trace at an interior point of one coplanar Jz patch."""
    half = .5*h
    disk = half - max(abs(u), abs(v))
    far = min(time, math.hypot(half + abs(u), half + abs(v)))
    if far <= 0. or not has_history(first[sid], last[sid], 0., far, time, dt):
        return
    values = cuda.local.array(3, dtype=float64)
    for i in range(3):
        values[i] = 0.
    stop = min(disk, time)
    left = 0.
    for k in range(int(math.floor(2.*time/dt)), -1, -1):
        cut = time - .5*k*dt
        if cut >= stop:
            break
        if cut > left:
            values[0] += disk_interval(history, sid, left, cut, time, dt, available, invalid)
            left = cut
    values[0] += disk_interval(history, sid, left, stop, time, dt, available, invalid)
    # The full disk has zero odd magnetic integral. The outer quadrants
    # have a positive lower radius and use the unchanged P55DZ quadrature.
    for quadrant in range(4):
        su = 1. if quadrant < 2 else -1.
        sv = 1. if quadrant % 2 == 0 else -1.
        b, d = half + su*u, half + sv*v
        end = min(time, math.hypot(b, d))
        mid1, mid2 = min(end, min(b, d)), min(end, max(b, d))
        clock_segments(history, sid, 0., 0., b, 0., d, su, sv, b, d, disk, mid1,
                       time, dt, available, 4, invalid, values)
        clock_segments(history, sid, 0., 0., b, 0., d, su, sv, b, d, mid1, mid2,
                       time, dt, available, 4, invalid, values)
        clock_segments(history, sid, 0., 0., b, 0., d, su, sv, b, d, mid2, end,
                       time, dt, available, 4, invalid, values)
    for i in range(3):
        terms[i] = values[i]*h/(4.*math.pi)


def identify_patch(point, shape, left, h, dt):
    """Verify the known D072 coincident face and the causal gap to every other face."""
    patch = None
    for axis, native in enumerate(native_shapes(shape)):
        ids = np.arange(int(np.prod(native)))
        ijk = np.column_stack(np.unravel_index(ids, native))
        cell_offset = np.ones(3)*.5
        extent = np.zeros(3)
        if axis:
            cell_offset[axis-1] = 0.
            extent = h*cell_offset
        rel = point - (left + h*(ijk + cell_offset))
        distances = np.linalg.norm(np.maximum(np.abs(rel) - extent, 0.), axis=1)
        special = np.flatnonzero(distances <= 1e-13)
        if len(special):
            if axis != 3 or len(special) != 1 or patch is not None:
                raise ValueError('Unsupported passive probe coincidence')
            sid = int(special[0])
            u, v = rel[sid, :2]
            if max(abs(u), abs(v)) >= h/2 - 1e-13:
                raise ValueError('Passive probe lies on a patch edge')
            patch = sid, float(u), float(v)
            distances[sid] = np.inf
        if float(distances.min()) <= dt:
            raise ValueError('Another probe has insufficient natural-clock causal margin')
    return patch


class OnlineIncident:
    """Full native support with conservative bounds on exact-zero time rows."""

    def __init__(self, cp, solver, crop, dt, steps, p3):
        self.cp, self.solver, self.dt = cp, solver, dt
        self.h = crop['spacing'][0]
        self.history = (solver.base.rho_GPU, solver.Jx_face_GPU,
                        solver.Jy_face_GPU, solver.Jz_face_GPU)
        self.sentinel, self.ready = 4*steps+1, -1
        self.first = tuple(cp.full(a.shape[1], self.sentinel, dtype=cp.int16) for a in self.history)
        self.last = tuple(cp.full(a.shape[1], -1, dtype=cp.int16) for a in self.history)
        ids = tuple(np.arange(a.shape[1], dtype=np.int64) for a in self.history)
        params = (cp, crop['shape'], np.asarray(crop['left_boundary']), np.asarray(crop['spacing']),
                  self.history, self.first, self.last)
        self.query = TiledQuery(*params, ids, dt)
        sid, self.u, self.v = p3
        self.sid = sid
        self.p3 = TiledQuery(*params, (*ids[:3], ids[3][ids[3] != sid]), dt)
        self.tiles = []
        for query in (self.query, self.p3):
            self.tiles.append(tuple((cp.maximum(tiles, 0), tiles >= 0, bounds)
                                    for tiles, bounds, _ in query.tables))
        self.counts = np.zeros((4, 2), dtype=np.int64)

    def update(self, tick):
        if tick != self.solver.last_tick or not self.ready < tick < self.sentinel:
            raise RuntimeError('Unexpected live V032 history clock')
        cp = self.cp
        for history, first, last in zip(self.history, self.first, self.last):
            for row in range(self.ready + 1, tick + 1):
                active = history[row] != 0.
                cp.copyto(first, np.int16(row), where=active & (last < 0))
                cp.copyto(last, np.int16(row), where=active)
        for tables in self.tiles:
            for i, (ids, valid, bounds) in enumerate(tables):
                first = cp.where(valid, self.first[i][ids], self.sentinel).min(axis=1)
                last = cp.where(valid, self.last[i][ids], -1).max(axis=1)
                bounds[:, 6] = cp.where(last < 0, self.sentinel+4, cp.maximum(first-3, 0))*self.dt
                bounds[:, 7] = (last+3)*self.dt
        self.ready = tick

    def evaluate(self, points, tick, guard):
        # Physics queries and separated diagnostics only have access to rows
        # at or before the requested time, including the odd local update.
        result, counts = self.query.evaluate(points, tick, min(tick, self.ready), guard)
        self.counts += counts
        return result

    def delayed_probe(self, point, tick, guard):
        if self.ready != tick+4:
            raise RuntimeError('Coplanar passive diagnostic must be buffered one coarse step')
        result, counts = self.p3.evaluate(point, tick, self.ready, guard)
        self.counts += counts
        values = self.cp.zeros(3, dtype=self.cp.float64)
        invalid = self.cp.zeros(2, dtype=self.cp.int64)
        on_patch[1, 1](self.history[3], self.first[3], self.last[3], self.sid,
                       self.u, self.v, self.h, tick*self.dt, self.dt, self.ready, values, invalid)
        if bool(self.cp.any(invalid).item()):
            raise RuntimeError('Passive coplanar probe requested an uncommitted row')
        result[0, [2, 3, 4]] += self.cp.asnumpy(values)
        if not np.isfinite(result).all():
            raise RuntimeError('Coplanar passive probe is nonfinite')
        return result[0]
