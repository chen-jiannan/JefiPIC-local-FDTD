"""Natural clock sampling on the original center/face histories."""

import math

from numba import cuda

from clock_kernels import clock_offsets, query_nodes


@cuda.jit(device=True, inline=True)
def pair_value(history, slot, layout, distance, time, dt, available, invalid):
    retarded = time - distance
    if distance <= 1e-19 or retarded < 0.:
        return 0., 0.
    value_offset, derivative_offset = clock_offsets(layout, 3)
    z = retarded / dt
    value_time = z + value_offset
    derivative_time = z + derivative_offset
    value_row = int(math.floor(value_time))
    derivative_row = int(math.floor(derivative_time))
    upper = max(value_row, derivative_row) + 1
    if upper > available or upper >= history.shape[0] - 1:
        cuda.atomic.add(invalid, 0, 1)
        return 0., 0.
    return query_nodes(history, slot, value_row, value_time - value_row,
                       derivative_row, derivative_time - derivative_row, dt)
