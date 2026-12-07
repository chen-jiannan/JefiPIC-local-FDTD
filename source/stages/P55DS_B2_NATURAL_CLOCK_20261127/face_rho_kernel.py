"""Retarded V6.1 center-charge contribution for the P55CI PEC queries."""

import math

from numba import cuda


FROZEN_CENTER_SOURCE_SHA256 = '5b62cccfef282d3455374d32ac6924f91e68ac9b23c59af422c5b0f1c52f602d'


@cuda.jit(device=True)
def r_distance(x1, y1, z1, x2, y2, z2):
    return math.sqrt((x1-x2)**2+(y1-y2)**2+(z1-z2)**2)


@cuda.jit(device=True)
def retarded_time_index(t, dr, dt, len_time_snapshots, c):
    tr = t - dr/c
    if tr < 0.:
        return -1
    ti = int(math.floor(tr/dt)%len_time_snapshots)
    if ti == len_time_snapshots - 1:
        return 0
    else:
        return ti + 1


@cuda.jit(device=True)
def real_position(i, d, left_boundary):
    return i*d + d/2 + left_boundary


@cuda.jit
def rho_only_incident_v61(
    rho_GPU_s, len_time_snapshots, dt, t,
    x_grid_size_o, y_grid_size_o, z_grid_size_o,
    x_grid_size_s, y_grid_size_s, z_grid_size_s,
    dx_o, dy_o, dz_o, dx_s, dy_s, dz_s,
    x_left_boundary_o, y_left_boundary_o, z_left_boundary_o,
    x_left_boundary_s, y_left_boundary_s, z_left_boundary_s,
    GEx, GEy, GEz, c, all_grids,
):
    """Evaluate both charge terms from the original V6.1 retarded history.

    This specialization requires identically zero centered current histories.
    The unchanged native face-current query supplies the current-generated E/B
    contributions. The caller still applies the original volume coefficient.
    """
    i_grid = cuda.grid(1)
    if i_grid >= all_grids:
        return

    # Keep the canonical ordering: observation index varies fastest.
    iz_o = i_grid % z_grid_size_o
    iz_rest_o = i_grid // z_grid_size_o
    iy_o = iz_rest_o % y_grid_size_o
    iy_rest_o = iz_rest_o // y_grid_size_o
    ix_o = iy_rest_o % x_grid_size_o
    ix_rest_o = iy_rest_o // x_grid_size_o
    i_o = iz_o + iy_o * z_grid_size_o + ix_o * z_grid_size_o * y_grid_size_o

    iz_s = ix_rest_o % z_grid_size_s
    iz_rest_s = ix_rest_o // z_grid_size_s
    iy_s = iz_rest_s % y_grid_size_s
    iy_rest_s = iz_rest_s // y_grid_size_s
    ix_s = iy_rest_s % x_grid_size_s
    i_s = iz_s + iy_s * z_grid_size_s + ix_s * z_grid_size_s * y_grid_size_s

    x_o, y_o, z_o = (real_position(ix_o, dx_o, x_left_boundary_o),
                     real_position(iy_o, dy_o, y_left_boundary_o),
                     real_position(iz_o, dz_o, z_left_boundary_o))
    x_s, y_s, z_s = (real_position(ix_s, dx_s, x_left_boundary_s),
                     real_position(iy_s, dy_s, y_left_boundary_s),
                     real_position(iz_s, dz_s, z_left_boundary_s))
    dr = r_distance(x_o, y_o, z_o, x_s, y_s, z_s)
    if dr > 10**(-19):
        rtime_i = retarded_time_index(t, dr, dt, len_time_snapshots, c)
        if rtime_i < -0.5:
            return
        if rtime_i == 0:
            rtime_i_minus = len_time_snapshots - 1
        elif rtime_i > 0:
            rtime_i_minus = rtime_i - 1

        rho_s, rho_minus_s = rho_GPU_s[rtime_i, i_s], rho_GPU_s[rtime_i_minus, i_s]
        prho_pt_s = (rho_s - rho_minus_s) / dt
        cuda.atomic.add(GEx, i_o, (x_o-x_s)/dr**3*rho_s + (x_o-x_s)/dr**2/c*prho_pt_s)
        cuda.atomic.add(GEy, i_o, (y_o-y_s)/dr**3*rho_s + (y_o-y_s)/dr**2/c*prho_pt_s)
        cuda.atomic.add(GEz, i_o, (z_o-z_s)/dr**3*rho_s + (z_o-z_s)/dr**2/c*prho_pt_s)
