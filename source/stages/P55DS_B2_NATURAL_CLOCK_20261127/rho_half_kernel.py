"""Center-charge E contribution with the original DQ lattice and exact source support."""

from numba import cuda

from face_rho_kernel import real_position, r_distance
from half_clock_device import pair_value


@cuda.jit
def rho_half(history, ids, selected, ny_s, nz_s, ny_o, nz_o,
             dx_s, dy_s, dz_s, dx_o, dy_o, dz_o,
             lx_s, ly_s, lz_s, lx_o, ly_o, lz_o,
             dt, time, available, ex, ey, ez, invalid):
    pair = cuda.grid(1)
    if pair >= ids.size * selected.size:
        return
    out = pair % selected.size
    oid = selected[out]
    sid = ids[pair // selected.size]
    xo = real_position(oid // (ny_o*nz_o), dx_o, lx_o)
    yo = real_position((oid // nz_o) % ny_o, dy_o, ly_o)
    zo = real_position(oid % nz_o, dz_o, lz_o)
    xs = real_position(sid // (ny_s*nz_s), dx_s, lx_s)
    ys = real_position((sid // nz_s) % ny_s, dy_s, ly_s)
    zs = real_position(sid % nz_s, dz_s, lz_s)
    distance = r_distance(xo, yo, zo, xs, ys, zs)
    value, derivative = pair_value(history, sid, 0, distance, time, dt, available, invalid)
    if value == 0. and derivative == 0.:
        return
    cuda.atomic.add(ex, out, (xo-xs)/distance**3*value + (xo-xs)/distance**2*derivative)
    cuda.atomic.add(ey, out, (yo-ys)/distance**3*value + (yo-ys)/distance**2*derivative)
    cuda.atomic.add(ez, out, (zo-zs)/distance**3*value + (zo-zs)/distance**2*derivative)
