"""Device-resident cuboid PEC boundary and original surface extraction rules."""

from dataclasses import dataclass

import numpy as np

from yee_sigma import ClosedYeeSigma


@dataclass(frozen=True)
class TangentialBoundary:
    field_indices: object
    first_pair: object
    second_pair: object
    shared: object
    counts: object


class GpuSurface:
    """Keep only the frozen field/surface indexing and move its arithmetic to the GPU."""

    def __init__(self, cp, case, geom):
        self.cp = cp
        self.count = case.N
        self.bounds = np.asarray(geom.surface_indices, dtype=np.int64).reshape(3, 2)
        self.normals = cp.asarray(case.normal, dtype=cp.float64)
        self.area = cp.asarray(case.area_weight, dtype=cp.float64)
        self.slices = tuple(case.face_slice(face) for face in range(6))
        self.face_shapes = tuple(tuple(map(int, shape)) for shape in case.face_shapes)
        base_shape = np.asarray(geom.shape, dtype=np.int64)
        self.e_shapes = tuple(tuple(base_shape + np.eye(3, dtype=np.int64)[axis]) for axis in range(3))
        self.b_shapes = tuple(tuple(base_shape + 1 - np.eye(3, dtype=np.int64)[axis]) for axis in range(3))
        self.boundary = self._build_boundary()
        self.legacy_e, self.half_b = self._build_sampling()

        # Reuse the original closed-flux geometry validation and slices.
        extractor = ClosedYeeSigma(case, geom)
        self._closed_face_slices = extractor._slices
        self._closed_volume_slices = extractor._volume_slices
        self._volume_shape = tuple(extractor._volume_shape)
        self._area_ratio = cp.asarray(extractor._area_ratio, dtype=cp.float64)
        self._h2 = extractor._h2
        self._flux_bad = cp.zeros((), dtype=cp.bool_)
        self._max_flux_telescope_gate_ratio = cp.zeros((), dtype=cp.float64)
        self._max_flux_transfer_gate_ratio = cp.zeros((), dtype=cp.float64)
        self._flux_frames = 0

    def _face_rows(self, face):
        axis, side = divmod(face, 2)
        tangents = [k for k in range(3) if k != axis]
        grid = [np.arange(lo, hi + 1, dtype=np.int64) for lo, hi in self.bounds]
        grid[axis] = np.array([self.bounds[axis, side]], dtype=np.int64)
        coords = np.stack(np.meshgrid(*grid, indexing='ij'), axis=-1).reshape(*self.face_shapes[face], 3)
        return axis, side, tangents, coords

    def _indices(self, coordinates, shape):
        flat = coordinates.reshape(-1, 3)
        return np.ravel_multi_index(flat.T, shape)

    def _build_boundary(self):
        # CPU setup only. The frozen face order is x-/x+/y-/y+/z-/z+.
        targets = [{} for _ in range(3)]
        for face in range(6):
            _, _, tangents, coordinates = self._face_rows(face)
            rows = np.arange(self.slices[face].start, self.slices[face].stop).reshape(self.face_shapes[face])
            for direction, component in enumerate(tangents):
                begin = [slice(None)] * 2
                end = [slice(None)] * 2
                begin[direction] = slice(None, -1)
                end[direction] = slice(1, None)
                begin, end = tuple(begin), tuple(end)
                # The frozen code assigns each staggered tangent at the upper center's index.
                field_indices = self._indices(coordinates[end], self.e_shapes[component])
                for index, left, right in zip(field_indices, rows[begin].ravel(), rows[end].ravel()):
                    targets[component].setdefault(index, []).append((left, right))

        result = []
        for entries in targets:
            ordered = sorted(entries)
            first, second, counts = [], [], []
            for index in ordered:
                pairs = entries[index]
                if len(pairs) not in (1, 2):
                    raise ValueError('Invalid number of prescribed faces for a tangential Yee field')
                first.append(pairs[0])
                second.append(pairs[-1])
                counts.append(len(pairs))
            count = np.asarray(counts, dtype=np.float64)
            result.append(TangentialBoundary(
                self.cp.asarray(ordered, dtype=self.cp.int32),
                self.cp.asarray(first, dtype=self.cp.int32),
                self.cp.asarray(second, dtype=self.cp.int32),
                self.cp.asarray(count == 2), self.cp.asarray(count),
            ))
        return tuple(result)

    def _build_sampling(self):
        legacy_e, half_b = [], []
        for face in range(6):
            axis, side, tangents, coordinates = self._face_rows(face)
            near = coordinates.copy()
            near[..., axis] += side
            far = coordinates.copy()
            far[..., axis] += -1 if side == 0 else 2
            legacy_e.append(tuple(self.cp.asarray(self._indices(plane, self.e_shapes[axis]), dtype=self.cp.int32)
                                  for plane in (near, far)))
            vectors = []
            for component in tangents:
                # Native B tangent uses the two samples adjacent in the other tangential axis.
                average_axis = next(k for k in tangents if k != component)
                indices = []
                for plane in (near, far):
                    neighbor = plane.copy()
                    neighbor[..., average_axis] += 1
                    indices.extend(self.cp.asarray(self._indices(nodes, self.b_shapes[component]), dtype=self.cp.int32)
                                   for nodes in (plane, neighbor))
                vectors.append((component, *indices))
            half_b.append(tuple(vectors))
        return tuple(legacy_e), tuple(half_b)

    def _check_incident(self, incident):
        if incident.shape != (self.count, 6) or incident.dtype != np.float64:
            raise ValueError('Expected normalized float64 incident E and B on all six faces')

    def apply_boundary(self, fields, incident):
        """Apply the frozen tangential PEC target on the sparse boundary degrees of freedom."""
        self._check_incident(incident)
        cp = self.cp
        residual = cp.asarray(0., dtype=cp.float64)
        magnitude = cp.asarray(1e-30, dtype=cp.float64)
        for component, plan in enumerate(self.boundary):
            field = fields[component].reshape(-1)
            values = incident[:, component]
            first = -0.5 * (values[plan.first_pair[:, 0]] + values[plan.first_pair[:, 1]])
            second = -0.5 * (values[plan.second_pair[:, 0]] + values[plan.second_pair[:, 1]])
            target = ((0. + first) + cp.where(plan.shared, second, 0.)) / plan.counts
            field[plan.field_indices] = target
            applied = field[plan.field_indices]
            residual = cp.maximum(residual, cp.max(cp.abs(applied - target)))
            magnitude = cp.maximum(magnitude, cp.max(cp.abs(target)))
        return residual / magnitude

    def sample_legacy_sigma(self, fields, incident):
        """Sample the original one-sided 1.5 near − 0.5 far charge diagnostic."""
        self._check_incident(incident)
        cp = self.cp
        scattered = cp.empty(self.count, dtype=cp.float64)
        for face, (near, far) in enumerate(self.legacy_e):
            axis, side = divmod(face, 2)
            sign = 1. if side else -1.
            field = fields[axis].reshape(-1)
            emf_near, emf_far = sign * field[near], sign * field[far]
            scattered[self.slices[face]] = 1.5 * emf_near - 0.5 * emf_far
        return cp.sum(incident[:, :3] * self.normals, axis=1) + scattered

    def sample_half_current(self, fields):
        """Extract scattered n × B on the original native half clock."""
        cp = self.cp
        tangent_b = cp.zeros((self.count, 3), dtype=cp.float64)
        magnetic = tuple(field.reshape(-1) for field in fields[3:])
        for face, vectors in enumerate(self.half_b):
            for component, near0, near1, far0, far1 in vectors:
                field = magnetic[component]
                near = 0.5 * (field[near0] + field[near1])
                far = 0.5 * (field[far0] + field[far1])
                tangent_b[self.slices[face], component] = 1.5 * near - 0.5 * far
        return cp.cross(self.normals, tangent_b)

    def finish_current(self, previous_incident, previous_half, current_half):
        """Publish K at the preceding E time after its two B half samples exist."""
        self._check_incident(previous_incident)
        return self.cp.cross(self.normals, previous_incident[:, 3:6]) + 0.5 * (previous_half + current_half)

    def sample_closed_sigma(self, fields, incident):
        """Return single-layer sigma and the five P55BV flux scalars on device."""
        self._check_incident(incident)
        cp = self.cp
        normal_values = []
        div_increment = cp.zeros(self._volume_shape, dtype=cp.float64)
        volume_abs_increment = cp.asarray(0., dtype=cp.float64)
        for axis, field in enumerate(fields[:3]):
            if field.shape != self.e_shapes[axis] or field.dtype != np.float64:
                raise ValueError('Electric field is not on the frozen staggered Yee grid')
            lower, upper = self._closed_face_slices[axis]
            normal_values.extend((-field[lower].ravel(), field[upper].ravel()))
            difference = cp.diff(field[self._closed_volume_slices[axis]], axis=axis)
            div_increment += difference
            volume_abs_increment = volume_abs_increment + cp.abs(difference).sum()

        scattered = cp.concatenate(normal_values)
        incident_normal = cp.sum(incident[:, :3] * self.normals, axis=1)
        sigma = incident_normal + self._area_ratio * scattered
        scattered_flux = scattered.sum() * self._h2
        volume_flux = div_increment.sum() * self._h2
        absolute_scattered_flux = cp.abs(scattered).sum() * self._h2
        incident_flux = cp.sum(incident_normal * self.area)
        sigma_flux = cp.sum(sigma * self.area)

        telescope_error = cp.abs(scattered_flux - volume_flux)
        telescope_limit = 5e-14 * cp.maximum(absolute_scattered_flux, volume_abs_increment * self._h2)
        transfer_error = cp.abs(sigma_flux - incident_flux - scattered_flux)
        transfer_limit = 5e-14 * (absolute_scattered_flux + cp.sum(cp.abs(sigma) * self.area))
        bad = (~cp.all(cp.isfinite(sigma)) | ~cp.isfinite(volume_flux) | (telescope_error > telescope_limit)
               | (transfer_error > transfer_limit))
        self._flux_bad = cp.logical_or(self._flux_bad, bad)
        self._max_flux_telescope_gate_ratio = cp.maximum(
            self._max_flux_telescope_gate_ratio, telescope_error / cp.maximum(telescope_limit, 1e-300))
        self._max_flux_transfer_gate_ratio = cp.maximum(
            self._max_flux_transfer_gate_ratio, transfer_error / cp.maximum(transfer_limit, 1e-300))
        self._flux_frames += 1
        flux = cp.stack((scattered_flux, incident_flux, volume_flux, absolute_scattered_flux, sigma_flux))
        return sigma, flux

    def flux_audit(self):
        """Check the original telescope and conservative transfer gates after the replay."""
        return dict(frames_checked=self._flux_frames,
                    pass_flux_gates=not bool(self._flux_bad.item()),
                    max_telescope_gate_ratio=float(self._max_flux_telescope_gate_ratio.item()),
                    max_transfer_gate_ratio=float(self._max_flux_transfer_gate_ratio.item()))
