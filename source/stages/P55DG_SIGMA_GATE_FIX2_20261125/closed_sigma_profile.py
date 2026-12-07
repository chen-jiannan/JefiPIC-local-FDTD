"""Time the original closed Yee sigma path without adding evaluations."""

from hashlib import sha256
from operator import index
from pathlib import Path

import numpy as np

from gpu_surface import GpuSurface
from surface_profile import _elapsed, _event, _stats


GPU_SURFACE_SHA256 = '677f13f734c993e59d3dab9b04fd49e0de17889fe0cacce929ae7878e73bf718'
CLOSED_SIGMA_SUBSTAGES = (
    'workspace_init', 'face_normal_gather', 'volume_difference_accumulate',
    'volume_abs_reductions', 'sigma_assembly', 'flux_integrals',
    'flux_gate_and_state', 'five_flux_pack',
)


class ProfiledGpuSurface(GpuSurface):
    """Run the existing arithmetic once and record events on the original stream."""

    def __init__(self, cp, case, geom, *, coarse_steps=128):
        super().__init__(cp, case, geom)
        self._profile_coarse_steps = index(coarse_steps)
        if self._profile_coarse_steps < 2:
            raise ValueError('Closed-sigma profiling needs a first frame and steady frames')
        original = Path(__file__).with_name('gpu_surface.py')
        if sha256(original.read_bytes()).hexdigest() != GPU_SURFACE_SHA256:
            raise ValueError('Closed-sigma profiling requires the original GpuSurface source')
        self._closed_sigma_events = []

    def sample_closed_sigma(self, fields, incident, *, local_tick):
        """Keep the complete original operation sequence and audit updates."""
        if (index(local_tick) != 2 * len(self._closed_sigma_events)
                or len(self._closed_sigma_events) >= self._profile_coarse_steps):
            raise ValueError(f'Unexpected closed-sigma Yee frame at local update {local_tick}')
        if int(self.cp.cuda.get_current_stream().ptr) != 0:
            raise ValueError('Closed-sigma profiling requires the original legacy default stream')
        started = _event(self.cp)

        # Match GpuSurface.sample_closed_sigma. Only event markers are added.
        self._check_incident(incident)
        cp = self.cp
        normal_values = []
        div_increment = cp.zeros(self._volume_shape, dtype=cp.float64)
        volume_abs_increment = cp.asarray(0., dtype=cp.float64)
        initialized = _event(cp)
        axis_events = []
        previous = initialized
        for axis, field in enumerate(fields[:3]):
            if field.shape != self.e_shapes[axis] or field.dtype != np.float64:
                raise ValueError('Electric field is not on the frozen staggered Yee grid')
            lower, upper = self._closed_face_slices[axis]
            normal_values.extend((-field[lower].ravel(), field[upper].ravel()))
            gathered = _event(cp)
            difference = cp.diff(field[self._closed_volume_slices[axis]], axis=axis)
            div_increment += difference
            differenced = _event(cp)
            volume_abs_increment = volume_abs_increment + cp.abs(difference).sum()
            reduced = _event(cp)
            axis_events.append((previous, gathered, differenced, reduced))
            previous = reduced

        scattered = cp.concatenate(normal_values)
        incident_normal = cp.sum(incident[:, :3] * self.normals, axis=1)
        sigma = incident_normal + self._area_ratio * scattered
        assembled = _event(cp)
        scattered_flux = scattered.sum() * self._h2
        volume_flux = div_increment.sum() * self._h2
        absolute_scattered_flux = cp.abs(scattered).sum() * self._h2
        incident_flux = cp.sum(incident_normal * self.area)
        sigma_flux = cp.sum(sigma * self.area)
        integrated = _event(cp)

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
        audited = _event(cp)
        flux = cp.stack((scattered_flux, incident_flux, volume_flux, absolute_scattered_flux, sigma_flux))
        ended = _event(cp)
        self._closed_sigma_events.append((started, initialized, tuple(axis_events), assembled,
                                          integrated, audited, ended))
        return sigma, flux

    def closed_sigma_profile(self):
        """Summarize nonoverlapping event spans for the full prefix and warm frames."""
        n = self._profile_coarse_steps
        if len(self._closed_sigma_events) != n or self._flux_frames != n:
            raise RuntimeError('Expected one closed-sigma calculation and audit per coarse frame')
        cp = self.cp
        if int(cp.cuda.get_current_stream().ptr) != 0:
            raise ValueError('Read timings on the original legacy default stream')
        cp.cuda.Stream.null.synchronize()
        total = np.empty(n, dtype=np.float64)
        stages = np.empty((n, len(CLOSED_SIGMA_SUBSTAGES)), dtype=np.float64)
        axis = np.empty((n, 3, 3), dtype=np.float64)
        for i, (started, initialized, axes, assembled, integrated, audited, ended) in enumerate(
                self._closed_sigma_events):
            total[i] = _elapsed(cp, started, ended)
            for j, stamps in enumerate(axes):
                axis[i, j] = [_elapsed(cp, a, b) for a, b in zip(stamps[:-1], stamps[1:])]
            stages[i] = (
                _elapsed(cp, started, initialized), *axis[i].sum(axis=0),
                _elapsed(cp, axes[-1][-1], assembled), _elapsed(cp, assembled, integrated),
                _elapsed(cp, integrated, audited), _elapsed(cp, audited, ended),
            )
        for timings in (total, stages, axis):
            if not np.isfinite(timings).all() or np.any(timings < 0.):
                raise RuntimeError('Invalid closed-sigma CUDA event interval')
        if total[1:].sum() <= 0. or stages[1:].sum() <= 0.:
            raise RuntimeError('Closed-sigma CUDA events did not resolve actual work')

        warm_stage_s = stages[1:].sum(axis=0)
        return {
            'status': 'P55DF_CLOSED_SIGMA_PROFILE_COMPLETE',
            'coarse_steps': n,
            'sigma_calls': len(self._closed_sigma_events),
            'flux_audit': self.flux_audit(),
            'original_gpu_surface_sha256': GPU_SURFACE_SHA256,
            'local_updates_zero_based': list(range(0, 2 * n, 2)),
            'warm_first_coarse_step_zero_based': 1,
            'volume_shape': [int(v) for v in self._volume_shape],
            'stage_names': list(CLOSED_SIGMA_SUBSTAGES),
            'axis_stage_names': list(CLOSED_SIGMA_SUBSTAGES[1:4]),
            'timings_by_stage': {
                name: {'first_s': float(column[0]), 'all': _stats(column), 'warm': _stats(column[1:]),
                       'warm_share_of_partition': float(column[1:].sum() / warm_stage_s.sum())}
                for name, column in zip(CLOSED_SIGMA_SUBSTAGES, stages.T)
            },
            'warm_largest_stage': CLOSED_SIGMA_SUBSTAGES[int(np.argmax(warm_stage_s))],
            'warm_partition_sum_s': float(warm_stage_s.sum()),
            'whole_closed_sigma': {'first_s': float(total[0]), 'all': _stats(total), 'warm': _stats(total[1:])},
            'max_absolute_partition_vs_whole_event_error_s': float(np.max(np.abs(stages.sum(axis=1) - total))),
            'raw_substage_CUDA_event_s': stages.tolist(),
            'raw_axis_substage_CUDA_event_s': axis.tolist(),
            'raw_whole_closed_sigma_CUDA_event_s': total.tolist(),
            'timing_scope': ('CUDA event intervals on the unaltered legacy default stream. Axis intervals are '
                             'summed over three axes. The partition can include instrumented host enqueue gaps. '
                             'Warm omits the first even frame. These intervals exclude D2H and CPU mapper time.'),
        }
