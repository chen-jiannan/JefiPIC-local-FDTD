"""V032 mapped-surface query with fixed source and observer lattice indices."""

import math

from numba import cuda

from EMsolver.cuda_functions import r_distance, real_position, retarded_time_index


@cuda.jit
def _query_surface(
    rho, jx, jy, jz, source_indices, observer_indices, history_length, dt, time, c,
    nx_o, ny_o, nz_o, nx_s, ny_s, nz_s,
    dx_o, dy_o, dz_o, dx_s, dy_s, dz_s,
    lx_o, ly_o, lz_o, lx_s, ly_s, lz_s,
    ex, ey, ez, bx, by, bz,
):
    source_count = source_indices.size
    pair = cuda.grid(1)
    target_column = pair // source_count
    if target_column >= observer_indices.size:
        return
    source_column = pair - target_column * source_count

    # Geometry is decoded from the original full-grid indices. The active
    # source column is used only to address the compressed history buffers.
    target_index = observer_indices[target_column]
    iz_o = target_index % nz_o
    target_xy = target_index // nz_o
    iy_o = target_xy % ny_o
    ix_o = (target_xy // ny_o) % nx_o
    source_index = source_indices[source_column]
    iz_s = source_index % nz_s
    source_xy = source_index // nz_s
    iy_s = source_xy % ny_s
    ix_s = (source_xy // ny_s) % nx_s

    x_o = real_position(ix_o, dx_o, lx_o)
    y_o = real_position(iy_o, dy_o, ly_o)
    z_o = real_position(iz_o, dz_o, lz_o)
    x_s = real_position(ix_s, dx_s, lx_s)
    y_s = real_position(iy_s, dy_s, ly_s)
    z_s = real_position(iz_s, dz_s, lz_s)
    distance = r_distance(x_o, y_o, z_o, x_s, y_s, z_s)
    if not distance > 10 ** (-19):
        return

    current = retarded_time_index(time, distance, dt, history_length, c)
    if current < -0.5:
        return
    previous = history_length - 1 if current == 0 else current - 1

    density = rho[current, source_column]
    current_x = jx[current, source_column]
    current_y = jy[current, source_column]
    current_z = jz[current, source_column]
    rho_dt = (density - rho[previous, source_column]) / dt
    jx_dt = (current_x - jx[previous, source_column]) / dt
    jy_dt = (current_y - jy[previous, source_column]) / dt
    jz_dt = (current_z - jz[previous, source_column]) / dt

    # Preserve the frozen dense kernel's operation order and sign convention.
    # The host applies the same cell-volume normalization as the dense path.
    rx, ry, rz = x_o - x_s, y_o - y_s, z_o - z_s
    cuda.atomic.add(ex, target_column, rx / distance**3 * density + rx / distance**2 / c * rho_dt - 1 / distance / c**2 * jx_dt)
    cuda.atomic.add(ey, target_column, ry / distance**3 * density + ry / distance**2 / c * rho_dt - 1 / distance / c**2 * jy_dt)
    cuda.atomic.add(ez, target_column, rz / distance**3 * density + rz / distance**2 / c * rho_dt - 1 / distance / c**2 * jz_dt)
    cuda.atomic.add(bx, target_column, (ry * current_z - rz * current_y) / distance**3 + (ry * jz_dt - rz * jy_dt) / distance**2 / c)
    cuda.atomic.add(by, target_column, (rz * current_x - rx * current_z) / distance**3 + (rz * jx_dt - rx * jz_dt) / distance**2 / c)
    cuda.atomic.add(bz, target_column, (rx * current_y - ry * current_x) / distance**3 + (rx * jy_dt - ry * jx_dt) / distance**2 / c)


def launch_compact(history, source, obs, tick, dt, source_indices, observer_indices=None):
    """Return compact six-component fields in the given observer-index order.

    Both index arrays contain original C-order flat indices. Histories have
    shape (fine ticks, retained source cells) in source_indices order. This
    implements the normalized c=1 retarded, non-electrostatic scattered path.
    """
    import cupy as cp

    length, width = history[0].shape
    if not length or not width or width != source_indices.size:
        raise ValueError('Compact surface history does not match its source indices')
    if any(values.shape != (length, width) for values in history):
        raise ValueError('Compact surface histories must have identical shapes')

    if observer_indices is None:
        observer_indices = cp.arange(math.prod(obs['shape']), dtype=cp.int32)
    count = observer_indices.size
    if not count:
        return cp.empty((0, 6), dtype=cp.float64)

    fields = [cp.zeros(count, dtype=cp.float64) for _ in range(6)]
    pair_count = width * count
    _query_surface[(pair_count + 31) // 32, 32](
        *history, source_indices, observer_indices, length, dt, tick * dt, 1.,
        *obs['shape'], *source['shape'],
        *obs['spacing'], *source['spacing'],
        *obs['left_boundary'], *source['left_boundary'],
        *fields,
    )
    # Match numpy.prod rather than changing the frozen multiplication order.
    x_spacing, y_spacing, z_spacing = source['spacing']
    coefficient = float(x_spacing * y_spacing * z_spacing) / (4. * math.pi)
    return cp.stack([values * (coefficient if k < 3 else -coefficient)
                     for k, values in enumerate(fields)], axis=1)
