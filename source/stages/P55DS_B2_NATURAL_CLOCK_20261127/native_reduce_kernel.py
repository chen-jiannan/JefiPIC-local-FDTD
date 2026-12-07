"""P55DQ native face-J block sums with the natural half-step query."""

import math

from numba import cuda, float64


from half_clock_device import pair_value


REDUCTION_THREADS = 128


def block_count(num_observers, support_ids):
    """Return the number of observer, orientation and source-tile blocks."""
    return num_observers * sum((ids.size + REDUCTION_THREADS - 1) // REDUCTION_THREADS for ids in support_ids)


@cuda.jit(device=True, inline=True)
def _real_position(i, d, left):
    return i*d + 0.5*d + left


@cuda.jit(device=True, inline=True)
def _pair_fields(history, slot, orientation, rx, ry, rz, t, dt, available, invalid):
    rr = math.sqrt(rx*rx + ry*ry + rz*rz)
    current, derivative = pair_value(history, slot, orientation+1, rr, t, dt, available, invalid)
    if current == 0. and derivative == 0.:
        return 0., 0., 0.
    electric = -derivative/rr
    if orientation == 0:
        return electric, rz*current/rr**3 + rz*derivative/(rr*rr), -ry*current/rr**3 - ry*derivative/(rr*rr)
    if orientation == 1:
        return electric, -rz*current/rr**3 - rz*derivative/(rr*rr), rx*current/rr**3 + rx*derivative/(rr*rr)
    return electric, ry*current/rr**3 + ry*derivative/(rr*rr), -rx*current/rr**3 - rx*derivative/(rr*rr)


@cuda.jit(device=True, inline=True)
def _add_nonzero(values, observer, partial):
    if partial != 0.:
        cuda.atomic.add(values, observer, partial)


@cuda.jit
def staggered_current_support_reduce_half(
    Jx_hist, Jy_hist, Jz_hist,
    dt, t, available,
    ny_s, nz_s,
    selected, ny_o, nz_o,
    dx_o, dy_o, dz_o,
    dx_s, dy_s, dz_s,
    lx_o, ly_o, lz_o,
    lx_s, ly_s, lz_s,
    Jx_ids, Jy_ids, Jz_ids,
    GEx, GEy, GEz, GBx, GBy, GBz,
    invalid,
):
    """Use one 128-thread block per original observer, orientation and source tile."""
    tiles_x = (Jx_ids.size + REDUCTION_THREADS - 1) // REDUCTION_THREADS
    tiles_y = (Jy_ids.size + REDUCTION_THREADS - 1) // REDUCTION_THREADS
    tiles_z = (Jz_ids.size + REDUCTION_THREADS - 1) // REDUCTION_THREADS
    tiles = tiles_x + tiles_y + tiles_z
    block = cuda.blockIdx.x
    # These conditions are uniform across the block, before any barriers.
    if tiles == 0 or block >= selected.size * tiles:
        return
    io = block // tiles
    tile = block - io * tiles
    lane = cuda.threadIdx.x

    original_index = selected[io]
    ko = original_index % nz_o
    ro = original_index // nz_o
    jo = ro % ny_o
    io_x = ro // ny_o
    xo = _real_position(io_x, dx_o, lx_o)
    yo = _real_position(jo, dy_o, ly_o)
    zo = _real_position(ko, dz_o, lz_o)

    electric, magnetic_first, magnetic_second = 0., 0., 0.
    if tile < tiles_x:
        orientation = 0
        slot = tile * REDUCTION_THREADS + lane
        if slot < Jx_ids.size:
            s = Jx_ids[slot]
            k = s % nz_s
            r = s // nz_s
            j = r % ny_s
            i = r // ny_s
            xs = lx_s + i*dx_s
            ys = ly_s + (j+0.5)*dy_s
            zs = lz_s + (k+0.5)*dz_s
            electric, magnetic_first, magnetic_second = _pair_fields(
                Jx_hist, s, 0, xo-xs, yo-ys, zo-zs, t, dt, available, invalid)
    elif tile < tiles_x + tiles_y:
        orientation = 1
        slot = (tile - tiles_x) * REDUCTION_THREADS + lane
        if slot < Jy_ids.size:
            s = Jy_ids[slot]
            k = s % nz_s
            r = s // nz_s
            j = r % (ny_s+1)
            i = r // (ny_s+1)
            xs = lx_s + (i+0.5)*dx_s
            ys = ly_s + j*dy_s
            zs = lz_s + (k+0.5)*dz_s
            electric, magnetic_first, magnetic_second = _pair_fields(
                Jy_hist, s, 1, xo-xs, yo-ys, zo-zs, t, dt, available, invalid)
    else:
        orientation = 2
        slot = (tile - tiles_x - tiles_y) * REDUCTION_THREADS + lane
        if slot < Jz_ids.size:
            s = Jz_ids[slot]
            k = s % (nz_s+1)
            r = s // (nz_s+1)
            j = r % ny_s
            i = r // ny_s
            xs = lx_s + (i+0.5)*dx_s
            ys = ly_s + (j+0.5)*dy_s
            zs = lz_s + k*dz_s
            electric, magnetic_first, magnetic_second = _pair_fields(
                Jz_hist, s, 2, xo-xs, yo-ys, zo-zs, t, dt, available, invalid)

    # All lanes write a triplet and participate, including padding and zero pairs.
    partials = cuda.shared.array((3, REDUCTION_THREADS), dtype=float64)
    partials[0, lane] = electric
    partials[1, lane] = magnetic_first
    partials[2, lane] = magnetic_second
    cuda.syncthreads()
    stride = REDUCTION_THREADS // 2
    while stride:
        if lane < stride:
            partials[0, lane] += partials[0, lane + stride]
            partials[1, lane] += partials[1, lane + stride]
            partials[2, lane] += partials[2, lane + stride]
        cuda.syncthreads()
        stride //= 2

    if lane == 0:
        if orientation == 0:
            _add_nonzero(GEx, io, partials[0, 0])
            _add_nonzero(GBy, io, partials[1, 0])
            _add_nonzero(GBz, io, partials[2, 0])
        elif orientation == 1:
            _add_nonzero(GEy, io, partials[0, 0])
            _add_nonzero(GBx, io, partials[1, 0])
            _add_nonzero(GBz, io, partials[2, 0])
        else:
            _add_nonzero(GEz, io, partials[0, 0])
            _add_nonzero(GBx, io, partials[1, 0])
            _add_nonzero(GBy, io, partials[2, 0])
