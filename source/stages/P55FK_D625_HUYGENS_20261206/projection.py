"""Finite-distance time-domain Love projection for vacuum E/B histories.

The electric and magnetic sheet terms use the same finite-distance
Green functions and signs as P55BS. Input and output field components
are Ex, Ey, Ez in V/m followed by Bx, By, Bz in tesla.
"""

import numpy as np


C = 299792458.0
FIELD_SCALE = np.array([1.0, 1.0, 1.0, C, C, C])


def _surface_dimensions(bounds_m, spacing_m):
    bounds = np.asarray(bounds_m, dtype=np.float64)
    h = float(spacing_m)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("Expected finite lower and upper cuboid corners")
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError("Expected positive finite panel spacing")
    extent = bounds[1] - bounds[0]
    sizes = np.rint(extent / h).astype(np.int64)
    if np.any(sizes < 1) or not np.allclose(extent, sizes * h, rtol=0.0, atol=1e-10 * h):
        raise ValueError("Closed cuboid extents must be positive multiples of the panel spacing")
    return bounds, h, sizes


def surface_geometry(bounds_m, spacing_m):
    """Build disjoint midpoint panels in xlo/xhi/ylo/yhi/zlo/zhi order."""
    bounds, h, sizes = _surface_dimensions(bounds_m, spacing_m)
    points = []
    normals = []
    labels = []
    for axis in range(3):
        tangents = [a for a in range(3) if a != axis]
        offsets = [
            bounds[0, tangent] + (np.arange(sizes[tangent]) + 0.5) * h
            for tangent in tangents
        ]
        u, v = np.meshgrid(*offsets, indexing="ij")
        for side in (0, 1):
            face_points = np.empty((u.size, 3), dtype=np.float64)
            face_points[:, axis] = bounds[side, axis]
            face_points[:, tangents[0]] = u.ravel()
            face_points[:, tangents[1]] = v.ravel()
            face_normals = np.zeros_like(face_points)
            face_normals[:, axis] = 2 * side - 1
            points.append(face_points)
            normals.append(face_normals)
            labels.append(np.full(u.size, 2 * axis + side, np.int8))
    points = np.concatenate(points)
    return points, np.concatenate(normals), np.full(len(points), h * h), np.concatenate(labels)


def validate_surface(points_m, normals, areas_m2, face, bounds_m, spacing_m):
    """Check panel locations, normals and areas against all six lattice faces."""
    bounds, h, sizes = _surface_dimensions(bounds_m, spacing_m)
    points = np.asarray(points_m)
    normals = np.asarray(normals)
    areas = np.asarray(areas_m2)
    face = np.asarray(face)
    if face.ndim != 1 or points.shape != (len(face), 3) or normals.shape != points.shape or areas.shape != face.shape:
        raise ValueError("Inconsistent surface array shapes")
    if not np.isfinite(points).all() or not np.array_equal(np.unique(face), np.arange(6)):
        raise ValueError("Expected finite panels on exactly six labeled faces")
    if not np.allclose(areas, h * h, rtol=2e-13, atol=0.0):
        raise ValueError("Panel areas differ from midpoint lattice areas")
    counts = []
    for label in range(6):
        axis, side = divmod(label, 2)
        tangents = [a for a in range(3) if a != axis]
        selected = face == label
        face_points = points[selected]
        face_shape = tuple(sizes[tangents])
        if len(face_points) != face_shape[0] * face_shape[1]:
            raise ValueError(f"Incomplete face {label}")
        outward = np.eye(3)[axis] * (2 * side - 1)
        if not np.all(normals[selected] == outward):
            raise ValueError(f"Incorrect outward normal on face {label}")
        uv = np.rint((face_points[:, tangents] - bounds[0, tangents]) / h - 0.5).astype(np.int64)
        order = np.ravel_multi_index(uv.T, face_shape)
        if not np.array_equal(np.sort(order), np.arange(len(face_points))):
            raise ValueError(f"Missing or duplicate panel on face {label}")
        if (not np.allclose(face_points[:, axis], bounds[side, axis], rtol=0.0, atol=1e-10 * h)
                or not np.allclose(face_points[:, tangents], bounds[0, tangents] + (uv + 0.5) * h,
                                   rtol=0.0, atol=1e-10 * h)):
            raise ValueError(f"Panel positions on face {label} are not lattice midpoints")
        counts.append(len(face_points))
    return {"panel_counts": counts, "panels": len(face), "spacing_m": h,
            "bounds_m": bounds.tolist(), "total_area_m2": float(np.sum(areas))}


def _validate_clock(times_s, nframes):
    times = np.asarray(times_s, dtype=np.float64)
    if times.shape != (nframes,) or len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("Expected one finite timestamp per history frame")
    dt = (times[-1] - times[0]) / (len(times) - 1)
    if times[0] != 0.0 or dt <= 0.0:
        raise ValueError("History clock must start at zero and advance")
    if not np.allclose(times, np.arange(nframes) * dt, rtol=1e-12, atol=1e-12 * dt):
        raise ValueError("History must have uniform physical time spacing")
    return dt


def coverage(times_s, point_m, obs_times_s, points_m, *, interpolation="cubic", zero_prehistory=False):
    """Validate causal stencil support without touching the field history."""
    points = np.asarray(points_m, dtype=np.float64)
    point = np.asarray(point_m, dtype=np.float64)
    observed = np.asarray(obs_times_s, dtype=np.float64)
    if point.shape != (3,) or points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("Invalid observer or panel coordinates")
    if not np.isfinite(point).all() or not np.isfinite(points).all():
        raise ValueError("Observer and panel coordinates must be finite")
    if np.all((point >= points.min(axis=0)) & (point <= points.max(axis=0))):
        raise ValueError("The exterior Love projection requires the observer outside the closed box")
    if observed.ndim != 1 or not len(observed) or not np.isfinite(observed).all() or np.any(np.diff(observed) <= 0.0):
        raise ValueError("Observation times must be finite and strictly increasing")
    times = np.asarray(times_s, dtype=np.float64)
    dt = _validate_clock(times, len(times))
    if interpolation not in ("linear", "cubic"):
        raise ValueError("Use linear or cubic time interpolation")
    cubic = interpolation == "cubic"
    radius = np.linalg.norm(point - points, axis=1)
    delays = radius / C
    first, last = observed[0] - delays.max(), observed[-1] - delays.min()
    first_tick = int(np.floor(first / dt)) - int(cubic)
    last_tick = int(np.floor(last / dt)) + 1 + int(cubic)
    if first_tick < 0 and not zero_prehistory:
        raise ValueError("First interpolation stencil requires prehistory")
    if last_tick >= len(times):
        raise ValueError(f"Last interpolation stencil needs row {last_tick}, beyond retained row {len(times) - 1}")
    if delays.min() <= (2 if cubic else 1) * dt:
        raise ValueError("Interpolation lookahead can reach the observation time")
    return {"interpolation": interpolation, "dt_s": dt, "radius_range_m": [float(radius.min()), float(radius.max())],
            "retarded_range_s": [float(first), float(last)], "inclusive_ticks": [first_tick, last_tick],
            "uses_zero_prehistory": first_tick < 0,
            "min_observer_time_slack_s": float(delays.min() - (2 if cubic else 1) * dt)}


def _time_sample(fields, tick, panel_indices, dt, cubic, zero_prehistory):
    index = np.floor(tick).astype(np.int64)
    phase = (tick - index)[:, None]

    def gather(rows):
        if zero_prehistory and np.any(rows < 0):
            result = fields[np.maximum(rows, 0), panel_indices, :]
            result[rows < 0] = 0.0
            return result
        return fields[rows, panel_indices, :]

    before = gather(index)
    after = gather(index + 1)
    delta = after - before
    if not cubic:
        return (before + phase * delta) * FIELD_SCALE, delta * (FIELD_SCALE / (C * dt))
    slope0 = (after - gather(index - 1)) / 2.0
    slope1 = (gather(index + 2) - before) / 2.0
    q = 3.0 * delta - 2.0 * slope0 - slope1
    r = -2.0 * delta + slope0 + slope1
    values = before + phase * (slope0 + phase * (q + phase * r))
    derivatives = slope0 + phase * (2.0 * q + 3.0 * phase * r)
    return values * FIELD_SCALE, derivatives * (FIELD_SCALE / (C * dt))


def _sheet_integrals(field, derivative, normals, rhat, w1, w2):
    """Use equivalent electric and magnetic sheets in scaled E, cB units."""
    e, cb = np.split(field, 2, axis=-1)
    de, dcb = np.split(derivative, 2, axis=-1)
    j = np.cross(normals, cb)
    dj = np.cross(normals, dcb)
    m = np.cross(e, normals)
    dm = np.cross(de, normals)
    qe = np.sum(normals * e, axis=1, keepdims=True)
    dqe = np.sum(normals * de, axis=1, keepdims=True)
    qm = np.sum(normals * cb, axis=1, keepdims=True)
    dqm = np.sum(normals * dcb, axis=1, keepdims=True)

    # Sum each sheet as in the P55BS electric and electromagnetic dual kernels.
    electric_sheet = np.concatenate((
        np.sum(qe * rhat * w2 + (dqe * rhat - dj) * w1, axis=0),
        np.sum(np.cross(j * w2 + dj * w1, rhat), axis=0),
    ))
    magnetic_sheet = np.concatenate((
        np.sum(-np.cross(m * w2 + dm * w1, rhat), axis=0),
        np.sum(qm * rhat * w2 + (dqm * rhat - dm) * w1, axis=0),
    ))
    return (electric_sheet + magnetic_sheet) / FIELD_SCALE


def project(fields_SI, times_s, points_m, normals, areas_m2, point_m, obs_times_s,
            *, interpolation="cubic", zero_prehistory=False):
    """Project one observer and return its waveform plus causal coverage.

    The FP64 history can be a memory map with shape (ticks, panels, 6).
    Each query reads only the required two or four samples of each panel
    and uses O(panels) scratch space. Geometry remains fixed across time.
    """
    fields = np.asarray(fields_SI)
    times = np.asarray(times_s, dtype=np.float64)
    points = np.asarray(points_m, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    areas = np.asarray(areas_m2, dtype=np.float64)
    point = np.asarray(point_m, dtype=np.float64)
    observed = np.asarray(obs_times_s, dtype=np.float64)
    if (fields.shape != (len(times), len(points), 6) or fields.dtype != np.dtype(np.float64)
            or normals.shape != points.shape or areas.shape != (len(points),)):
        raise ValueError("Expected consistent FP64 history and panel arrays")
    if not np.isfinite(normals).all() or not np.isfinite(areas).all() or np.any(areas <= 0.0):
        raise ValueError("Invalid panel normals or areas")

    support = coverage(times, point, observed, points, interpolation=interpolation,
                       zero_prehistory=zero_prehistory)
    if support["uses_zero_prehistory"] and np.any(fields[0] != 0.0):
        raise ValueError("Zero prehistory requires identically zero initial sampled fields")

    dt = support["dt_s"]
    offset = point - points
    radius = np.linalg.norm(offset, axis=1)
    delays = radius / C
    rhat = offset / radius[:, None]
    w1 = ((areas / (4.0 * np.pi)) / radius)[:, None]
    w2 = w1 / radius[:, None]
    panel_indices = np.arange(len(points))
    result = np.empty((len(observed), 6), dtype=np.float64)
    for frame, t in enumerate(observed):
        tick = (t - delays) / dt
        values, derivatives = _time_sample(fields, tick, panel_indices, dt,
                                           interpolation == "cubic", zero_prehistory)
        result[frame] = _sheet_integrals(values, derivatives, normals, rhat, w1, w2)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite projected field or history sample")
    return result, support
