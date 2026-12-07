"""G4 cached face-J counter alternatives and same-tile timing controls."""

from numba import cuda, float64, int32

from cache_eval import accumulate_taps, frozen_fallback, relative_key, sum_cached_tiles
from ea_tiled_query import THREADS
from ei_taps import accumulate_folded


@cuda.jit(device=True, inline=True)
def _support(history, first, last, sid, observer, axis, tick, available,
             source_lattice, observer_lattice, key_map, offsets, first_shell, safe):
    """Use the original cache support and let the frozen fallback audit exceptions."""
    key, u, v = relative_key(source_lattice, observer_lattice, sid, observer, axis, key_map)
    if key < 0 or not safe[key]:
        return True, 0, 0, 0, u, v
    start, end = offsets[key], offsets[key+1]
    shell0 = int(first_shell[key])
    reached = min(shell0+end-start, tick+1)
    if reached > shell0 and (tick-shell0+2 > available or tick-shell0+2 >= history.shape[0]-1):
        return True, 0, 0, 0, u, v
    lo = max(shell0, tick-int(last[sid]))
    hi = min(reached, tick-int(first[sid])+3)
    return False, start+lo-shell0, lo, hi, u, v


@cuda.jit(device=True, inline=True)
def _reflect_tangents(values, u, v):
    if v < 0:
        values[1] = -values[1]
    if u < 0:
        values[2] = -values[2]


@cuda.jit(device=True, inline=True)
def _finish_tile(values, lane, observer, output, block_count, fallback, fallback_pairs):
    """Finish the original IEEE FP64 tile reduction on all threads."""
    partials = cuda.shared.array((3, THREADS), dtype=float64)
    for i in range(3):
        partials[i, lane] = values[i]
    count = 0
    if block_count:
        count = cuda.syncthreads_count(int32(fallback))
    else:
        cuda.syncthreads()
    stride = THREADS//2
    while stride:
        if lane < stride:
            for i in range(3):
                partials[i, lane] += partials[i, lane+stride]
        cuda.syncthreads()
        stride //= 2
    if lane == 0:
        if count:
            cuda.atomic.add(fallback_pairs, 0, count)
        for i in range(3):
            if partials[i, 0] != 0.:
                cuda.atomic.add(output, (observer, i), partials[i, 0])


def _make_control(block_count, cached_path, fallback_path):
    @cuda.jit
    def dispatch(history, first, last, tiles, pairs, points,
                 ny, nz, lx, ly, lz, hx, hy, hz, axis, clock, dt, tick, available,
                 source_lattice, observer_lattice, key_map, offsets, first_shell, weights,
                 safe, output, invalid, fallback_pairs):
        lane = cuda.threadIdx.x
        pair = pairs[cuda.blockIdx.x]
        observer, tile = pair//tiles.shape[0], pair%tiles.shape[0]
        sid = tiles[tile, lane]
        values = cuda.local.array(3, dtype=float64)
        for i in range(3):
            values[i] = 0.
        fallback = False
        if sid >= 0 and first[sid] <= last[sid]:
            fallback, start, lo, hi, u, v = _support(
                history, first, last, sid, observer, axis, tick, available,
                source_lattice, observer_lattice, key_map, offsets, first_shell, safe)
            if cached_path and not fallback and lo < hi:
                accumulate_taps(history, sid, start, lo, hi, weights, tick, values)
                _reflect_tangents(values, u, v)
            if fallback_path and fallback:
                frozen_fallback(history, first, last, sid, observer, points,
                                ny, nz, lx, ly, lz, hx, hy, hz, axis, clock, dt, available, invalid, values)
        _finish_tile(values, lane, observer, output, block_count, fallback, fallback_pairs)
    return dispatch


# The production baseline remains the actual P55EG kernel, unmodified.
sum_block_count = _make_control(True, True, True)
sum_no_count = _make_control(False, True, True)
# Timing controls share launch, support checks and reduction. Their times are
# overlapping counterfactuals and their partial fields are never used online.
sum_cache_only = _make_control(False, True, False)
sum_fallback_only = _make_control(False, False, True)


@cuda.jit
def sum_folded(history, first, last, tiles, pairs, points,
               ny, nz, lx, ly, lz, hx, hy, hz, axis, clock, dt, tick, available,
               source_lattice, observer_lattice, key_map, offsets, first_shell, weights,
               safe, output, invalid, fallback_pairs, folded_weights):
    """Use the same block count and fallback with folded interior-shell weights."""
    lane = cuda.threadIdx.x
    pair = pairs[cuda.blockIdx.x]
    observer, tile = pair//tiles.shape[0], pair%tiles.shape[0]
    sid = tiles[tile, lane]
    values = cuda.local.array(3, dtype=float64)
    for i in range(3):
        values[i] = 0.
    fallback = False
    if sid >= 0 and first[sid] <= last[sid]:
        fallback, start, lo, hi, u, v = _support(
            history, first, last, sid, observer, axis, tick, available,
            source_lattice, observer_lattice, key_map, offsets, first_shell, safe)
        if fallback:
            frozen_fallback(history, first, last, sid, observer, points,
                            ny, nz, lx, ly, lz, hx, hy, hz, axis, clock, dt, available, invalid, values)
        elif lo < hi:
            accumulate_folded(history, sid, start, lo, hi, weights, folded_weights, tick, values)
            _reflect_tangents(values, u, v)
    _finish_tile(values, lane, observer, output, True, fallback, fallback_pairs)
