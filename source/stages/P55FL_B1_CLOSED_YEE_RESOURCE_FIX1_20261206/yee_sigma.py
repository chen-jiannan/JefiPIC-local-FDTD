"""Single-layer flux transfer from the native Yee control volume to PEC source rows."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class P55BOClock:
    """Local half-time updates and coarse finalized source states."""

    times_norm: np.ndarray
    volume_ticks: np.ndarray
    retained_native_ticks: np.ndarray
    source_dt_norm: float

    @classmethod
    def from_cfg(cls, cfg):
        steps = int(cfg["steps"])
        dt = float(cfg["dt_norm"])
        if steps < 1 or int(cfg["timefactor"]) != 4 or not np.isfinite(dt) or dt <= 0.:
            raise ValueError("Expected the original positive P55BO TF4 source clock")
        native = np.arange(2 * steps + 1, dtype=np.int64)
        return cls(native * (dt / 2), native * 2, native[:-1:2], dt)


@dataclass(frozen=True)
class SigmaFlux:
    sigma: np.ndarray
    scattered_flux: float
    incident_flux: float
    volume_flux: float
    absolute_scattered_flux: float


class ClosedYeeSigma:
    """Preserve every scattered dual-face flux at its original PEC mapper row.

    The archived incident field remains on the physical PEC plane with its
    original trapezoid measure. Only the scattered contribution uses the full
    h² dual-face measure. Samples and returned charge use the normalized local
    solver units. Surface fluxes use the corresponding normalized area.
    """

    def __init__(self, case, geom):
        self._normals = np.asarray(case.normal, dtype=np.float64)
        self._area = np.asarray(case.area_weight, dtype=np.float64)
        self._h = float(geom.spacing)
        self._shape = np.asarray(geom.shape, dtype=np.int64)
        origin = np.asarray(geom.origin_center)
        bounds = np.asarray(geom.surface_indices, dtype=np.int64).reshape(3, 2)
        if self._h <= 0. or np.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError("Degenerate native grid or PEC extent")
        low, high = bounds.T
        if (np.any(low - 0.5 <= geom.pml_cells)
                or np.any(high + 0.5 >= self._shape - 1 - geom.pml_cells)):
            raise ValueError("Closed Yee control surface is outside interior vacuum")
        counts = high - low + 1
        h2 = self._h**2
        expected_points, expected_normals, expected_shapes, expected_weights = [], [], [], []
        self._slices = []
        self._volume_slices = []
        for axis in range(3):
            tangents = np.delete(counts, axis)
            u, v = np.indices(tangents)
            extent = [slice(int(a), int(b + 1)) for a, b in bounds]
            lower, upper, volume = extent.copy(), extent.copy(), extent.copy()
            lower[axis], upper[axis] = int(low[axis]), int(high[axis] + 1)
            volume[axis] = slice(int(low[axis]), int(high[axis] + 2))
            self._slices.append((tuple(lower), tuple(upper)))
            self._volume_slices.append(tuple(volume))
            edge_u = ((u == 0) | (u == tangents[0] - 1)).astype(np.int8)
            edge_v = ((v == 0) | (v == tangents[1] - 1)).astype(np.int8)
            expected_area = h2 * 0.5**(edge_u + edge_v)
            for side, outward_sign in enumerate((-1, 1)):
                nodes = [np.arange(a, b + 1) for a, b in bounds]
                nodes[axis] = [bounds[axis, side]]
                xyz = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1).reshape(-1, 3)
                normal = np.eye(3)[axis] * outward_sign
                expected_points.append(origin + xyz * self._h)
                expected_normals.append(np.broadcast_to(normal, xyz.shape))
                expected_shapes.append(tangents)
                expected_weights.append(expected_area.ravel())
        self._volume_shape = counts
        self._h2 = h2
        np.testing.assert_array_equal(case.face_shapes, np.asarray(expected_shapes))
        offsets = np.r_[0, np.cumsum(np.prod(expected_shapes, axis=1))]
        np.testing.assert_array_equal(case.face_offsets, offsets)
        np.testing.assert_array_equal(case.face_id, np.repeat(np.arange(6), np.diff(offsets)))
        np.testing.assert_array_equal(self._normals, np.concatenate(expected_normals))
        np.testing.assert_allclose(case.xyz, np.concatenate(expected_points), rtol=0, atol=2e-12 * self._h)
        np.testing.assert_allclose(self._area, np.concatenate(expected_weights), rtol=2e-14, atol=0.)
        self._area_ratio = h2 / self._area

    def sample(self, fields, incident_EB):
        """Read outward normal E after the current native local update."""
        incident = np.asarray(incident_EB)
        if incident.shape != (len(self._area), 6) or incident.dtype != np.float64:
            raise ValueError("Expected normalized incident E/B on all original face rows")
        normal_components = []
        div_increment = np.zeros(self._volume_shape)
        volume_abs_increment = 0.
        for axis in range(3):
            field = fields[axis]
            shape = self._shape.copy()
            shape[axis] += 1
            if field.shape != tuple(shape) or field.dtype != np.float64:
                raise ValueError("Electric field is not on the frozen staggered Yee grid")
            lower, upper = self._slices[axis]
            normal_components.extend((-field[lower].ravel(), field[upper].ravel()))
            difference = np.diff(field[self._volume_slices[axis]], axis=axis)
            div_increment += difference
            volume_abs_increment += float(np.abs(difference).sum())

        scattered = np.concatenate(normal_components)
        incident_normal = np.sum(incident[:, :3] * self._normals, axis=1)
        scattered_flux = float(scattered.sum() * self._h2)
        volume_flux = float(div_increment.sum() * self._h2)
        absolute_scattered_flux = float(np.abs(scattered).sum() * self._h2)
        sigma = incident_normal + self._area_ratio * scattered
        if not np.isfinite(sigma).all() or not np.isfinite(volume_flux):
            raise ValueError("Nonfinite sampled native Yee flux")
        flux_sum_scale = max(absolute_scattered_flux, volume_abs_increment * self._h2)
        if abs(scattered_flux - volume_flux) > 5e-14 * flux_sum_scale:
            raise ValueError("Yee surface flux does not telescope to the native volume divergence")
        return SigmaFlux(sigma, scattered_flux, float(incident_normal @ self._area),
                         volume_flux, absolute_scattered_flux)
