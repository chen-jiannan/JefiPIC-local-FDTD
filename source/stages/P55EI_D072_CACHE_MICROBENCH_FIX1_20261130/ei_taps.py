"""Fold shared G4 shell coefficients by their common native history row."""

from time import perf_counter

from numba import cuda

from cache_build import MAX_TABLE_BYTES, RESERVE_BYTES, SCRATCH_MARGIN_BYTES
from cache_eval import accumulate_taps
from kit import QualityError, ResourceError


WARP_SIZE = 32
BUILD_THREADS = 128


@cuda.jit
def _fold_interiors(offsets, weight, folded):
    # One warp per template keeps adjacent folded rows on adjacent lanes.
    thread = cuda.grid(1)
    key = thread // WARP_SIZE
    if key+1 >= offsets.shape[0]:
        return
    start = offsets[key]
    stop = offsets[key+1]
    for row in range(start + thread % WARP_SIZE, stop-2, WARP_SIZE):
        for comp in range(3):
            folded[row, comp] = (
                weight[row, 2, comp] + weight[row+1, 1, comp] + weight[row+2, 0, comp])


@cuda.jit(device=True, inline=True)
def accumulate_folded(history, sid, interval_start, shell_start, shell_stop,
                      weights, folded_weights, tick, values):
    """Apply original G4 coefficients, grouped by source row within the live interval.

    For a shell k the three taps act on t-k+2, t-k+1 and t-k. Three
    successive shells share a source row. Only the interior of the actual
    admitted shell range is eligible for those precomputed three-way sums.
    The two rows on each edge use the appropriate original one or two taps.
    """
    size = shell_stop - shell_start
    if size < 3:
        if size > 0:
            accumulate_taps(history, sid, interval_start, shell_start, shell_stop, weights, tick, values)
        return

    start = interval_start
    end = start + size - 1
    first_row = tick - shell_start
    newest = history[first_row+2, sid]
    next_newest = history[first_row+1, sid]
    if newest != 0.:
        for comp in range(3):
            values[comp] += newest * weights[start, 0, comp]
    if next_newest != 0.:
        for comp in range(3):
            values[comp] += next_newest * (weights[start, 1, comp] + weights[start+1, 0, comp])

    for i in range(size-2):
        current = history[first_row-i, sid]
        if current != 0.:
            for comp in range(3):
                values[comp] += current * folded_weights[start+i, comp]

    next_oldest = history[first_row-(size-2), sid]
    oldest = history[first_row-(size-1), sid]
    if next_oldest != 0.:
        for comp in range(3):
            values[comp] += next_oldest * (weights[end-1, 2, comp] + weights[end, 1, comp])
    if oldest != 0.:
        for comp in range(3):
            values[comp] += oldest * weights[end, 2, comp]


def build_folded_table(cp, cache, guard):
    """Build interior weights while retaining the original G4 table for edges."""
    offset, base = cache['offsets'], cache['weights']
    if (offset.ndim != 1 or offset.size < 2 or offset.dtype != cp.int32
            or base.ndim != 3 or base.shape[1:] != (3, 3) or base.dtype != cp.float64):
        raise QualityError('Folding requires the immutable FP64 G4 shell cache')

    templates = offset.size - 1
    rows = base.shape[0]
    weight_bytes = rows * 3 * base.dtype.itemsize
    original_bytes = cache['stats']['memory_bytes']
    guard()
    stream = cp.cuda.get_current_stream()
    if stream.ptr != cp.cuda.Stream.null.ptr:
        raise QualityError('P55EI folding uses the original default CUDA stream')
    stream.synchronize()
    before = int(cp.cuda.runtime.memGetInfo()[0])
    if original_bytes + weight_bytes > MAX_TABLE_BYTES:
        raise ResourceError('Base and lag-folded G4 weights exceed the original 6 GiB table cap')
    if weight_bytes + RESERVE_BYTES + SCRATCH_MARGIN_BYTES > before:
        raise ResourceError('Lag-folded G4 weights would consume the reserved scratch or 8 GiB GPU margin')

    start = perf_counter()
    # Rows without all three in-template taps stay zero and are never read.
    folded = cp.zeros((rows, 3), dtype=cp.float64)
    launch_blocks = (templates*WARP_SIZE + BUILD_THREADS - 1) // BUILD_THREADS
    _fold_interiors[launch_blocks, BUILD_THREADS](offset, base, folded)
    stream.synchronize()
    wall = perf_counter()-start
    guard()
    after = int(cp.cuda.runtime.memGetInfo()[0])
    return folded, dict(
        build_wall_s=wall, added_device_array_bytes=int(folded.nbytes),
        base_and_folded_cache_bytes=int(original_bytes + folded.nbytes),
        device_free_before_bytes=before, device_free_after_bytes=after,
        templates=int(templates), shell_rows=int(rows),
        scope='FP64 grouping of the original G4 coefficients by native source row. '
              'The base table remains resident for clipped interval edges and short ranges.',
    )
