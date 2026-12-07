"""Measure closed sigma and verify the per-frame and cumulative flux audit."""

from operator import index
from time import perf_counter

import numpy as np

from gpu_surface import GpuSurface
from sigma_gate_kernel import FusedFluxGate
from surface_profile import _elapsed, _event


CHECKPOINTS = (63, 95, 127)
PAIR_COUNT = 6
WARMUPS = 2
MIN_SAVING = 0.05
MIN_PAIRED_WINS = 5
ARMS = ('original', 'candidate')
NUMERICAL_WITNESSES = (
    'telescope_error', 'telescope_limit', 'transfer_error', 'transfer_limit',
    'telescope_ratio', 'transfer_ratio', 'frame_bad',
)


def _audit_state(surface):
    return (surface._flux_bad, surface._max_flux_telescope_gate_ratio,
            surface._max_flux_transfer_gate_ratio, surface._flux_frames)


def _set_audit_state(surface, state):
    (surface._flux_bad, surface._max_flux_telescope_gate_ratio,
     surface._max_flux_transfer_gate_ratio, surface._flux_frames) = state


def _reference_witness(cp, sigma, area, scattered_flux, incident_flux, volume_flux,
                       absolute_scattered_flux, sigma_flux, volume_abs_increment, h2):
    telescope_error = cp.abs(scattered_flux - volume_flux)
    telescope_limit = 5e-14 * cp.maximum(absolute_scattered_flux, volume_abs_increment * h2)
    transfer_error = cp.abs(sigma_flux - incident_flux - scattered_flux)
    transfer_limit = 5e-14 * (absolute_scattered_flux + cp.sum(cp.abs(sigma) * area))
    bad = (~cp.all(cp.isfinite(sigma)) | ~cp.isfinite(volume_flux) | (telescope_error > telescope_limit)
           | (transfer_error > transfer_limit))
    telescope_ratio = telescope_error / cp.maximum(telescope_limit, 1e-300)
    transfer_ratio = transfer_error / cp.maximum(transfer_limit, 1e-300)
    return cp.stack((telescope_error, telescope_limit, transfer_error, transfer_limit,
                     telescope_ratio, transfer_ratio, bad.astype(cp.float64)))


class ScalarFusedSurface(GpuSurface):
    """Use the original closed-sigma path with a fused scalar audit."""

    def __init__(self, cp, case, geom, *, gate):
        super().__init__(cp, case, geom)
        self._gate = gate

    def sample_closed_sigma(self, fields, incident, *, witness=None):
        """Return the same sigma and flux outputs with fused audit state updates."""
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

        gate_inputs = (
            sigma, self.area, scattered_flux, incident_flux, volume_flux, absolute_scattered_flux,
            sigma_flux, volume_abs_increment, self._h2,
        )
        gate_witness = None if witness is None else cp.empty(len(NUMERICAL_WITNESSES), dtype=cp.float64)
        self._flux_bad, self._max_flux_telescope_gate_ratio, self._max_flux_transfer_gate_ratio = self._gate.apply(
            *gate_inputs, self._flux_bad, self._max_flux_telescope_gate_ratio,
            self._max_flux_transfer_gate_ratio, witness=gate_witness,
        )
        self._flux_frames += 1
        flux = cp.stack((scattered_flux, incident_flux, volume_flux, absolute_scattered_flux, sigma_flux))
        if witness is not None:
            witness['original'] = _reference_witness(cp, *gate_inputs)
            witness['candidate'] = gate_witness
        return sigma, flux


def _numeric_parity(original, candidate, expected_shape):
    if (original.dtype != np.float64 or candidate.dtype != np.float64
            or original.shape != expected_shape or candidate.shape != expected_shape):
        raise ValueError('Audit comparison requires matching FP64 outputs with the registered shape')
    finite = bool(np.all(np.isfinite(original)) and np.all(np.isfinite(candidate)))
    mismatched = int(np.count_nonzero(original != candidate))
    return {
        'values': int(original.size),
        'finite': finite,
        'mismatched_values': mismatched,
        'max_absolute_difference': float(np.max(np.abs(original - candidate))) if finite else None,
        'all_pass': finite and mismatched == 0,
    }


def _gate_timing(rows):
    values = np.asarray([
        [[pair[arm]['output_ready_wall_s'] for arm in ARMS] for pair in point['pairs']]
        for point in rows
    ], dtype=np.float64)
    if values.shape != (len(CHECKPOINTS), PAIR_COUNT, 2) or not np.isfinite(values).all() or np.any(values <= 0.):
        raise ValueError('The six paired wall measurements are incomplete or invalid')
    medians = np.median(values, axis=1).sum(axis=0)
    across_clocks = values.sum(axis=0)
    saving = float(1. - medians[1] / medians[0])
    wins = int(np.count_nonzero(across_clocks[:, 1] < across_clocks[:, 0]))
    return {
        'paired_repetitions': PAIR_COUNT,
        'relative_saving_min': MIN_SAVING,
        'paired_wins_min': MIN_PAIRED_WINS,
        'sum_of_checkpoint_median_wall_s': dict(zip(ARMS, medians.tolist())),
        'wall_s_by_pair_sum_across_checkpoints': dict(zip(ARMS, across_clocks.T.tolist())),
        'relative_wall_saving': saving,
        'candidate_wins': wins,
        'all_pass': saving >= MIN_SAVING and wins >= MIN_PAIRED_WINS,
    }


class SigmaGateBenchmark:
    """Copy three read-only Yee snapshots and benchmark after the real prefix."""

    def __init__(self, cp, case, geom, *, coarse_steps=128):
        if index(coarse_steps) <= CHECKPOINTS[-1]:
            raise ValueError('Expected the full registered short prefix for sigma checkpoints')
        self.cp = cp
        self.case = case
        self.geom = geom
        self.snapshots = {}
        compile_started = perf_counter()
        self._gate = FusedFluxGate(cp)
        self._gate.kernel.compile()
        self.kernel_compile_or_cache_load_wall_s = perf_counter() - compile_started
        self._check_kernel_launch()
        print('P55DG_SIGMA_GATE_KERNEL_READY', flush=True)

    def _check_kernel_launch(self):
        cp = self.cp
        zero = cp.asarray(0., dtype=cp.float64)
        one = cp.asarray(1., dtype=cp.float64)
        yes = cp.asarray(True, dtype=cp.bool_)
        no = cp.asarray(False, dtype=cp.bool_)
        witness = cp.empty((len(NUMERICAL_WITNESSES),), dtype=cp.float64)
        bad, telescope, transfer = self._gate.apply_reduced(
            yes, zero, one, zero, zero, one, one, zero, 1., no, zero, zero, witness=witness,
        )
        scalars = (bool(bad.item()), float(telescope.item()), float(transfer.item()))
        expected = np.array([1., 5e-14, 0., 5e-14, 1. / 5e-14, 0., 1.])
        if scalars != (True, expected[4], 0.) or not np.array_equal(cp.asnumpy(witness), expected):
            raise RuntimeError('P55DG CUDA scalar gate launch check failed before the prefix')

    def capture(self, local_tick, fields, incident, original):
        step, odd = divmod(index(local_tick), 2)
        if odd or step not in CHECKPOINTS:
            return
        if int(self.cp.cuda.get_current_stream().ptr) != 0:
            raise ValueError('Capture sigma checkpoints on the original legacy default stream')
        if step in self.snapshots or original._flux_frames != step:
            raise RuntimeError(f'Unexpected pre-audit state at coarse step {step}')
        original._check_incident(incident)
        electric = tuple(fields[:3])
        if len(electric) != 3 or any(
            f.shape != shape or f.dtype != np.float64 for f, shape in zip(electric, original.e_shapes)
        ):
            raise ValueError('Expected native staggered FP64 Yee electric fields')
        state = _audit_state(original)
        self.snapshots[step] = (tuple(f.copy() for f in electric), incident.copy(),
                                tuple(v.copy() for v in state[:3]) + (state[3],))

    def _timed(self, extractor, snapshot):
        fields, incident, state = snapshot
        _set_audit_state(extractor, state)
        cp = self.cp
        stream = cp.cuda.Stream.null
        stream.synchronize()
        start_wall = perf_counter()
        start_cuda = _event(cp)
        sigma, flux = extractor.sample_closed_sigma(fields, incident)
        stop_cuda = _event(cp)
        stream.synchronize()
        wall = perf_counter() - start_wall
        return {'output_ready_wall_s': wall, 'cuda_event_s': _elapsed(cp, start_cuda, stop_cuda)}, sigma, flux

    def _check(self, original, candidate, step, outputs):
        fields, incident, state = self.snapshots[step]
        cp = self.cp
        a_time, a_sigma, a_flux = outputs['original']
        b_time, b_sigma, b_flux = outputs['candidate']
        original_state = original.flux_audit()
        candidate_state = candidate.flux_audit()
        _set_audit_state(candidate, state)
        witnesses = {}
        witness_sigma, witness_flux = candidate.sample_closed_sigma(fields, incident, witness=witnesses)
        witnessed_state = candidate.flux_audit()
        a_sigma_host = cp.asnumpy(a_sigma)
        a_flux_host = cp.asnumpy(a_flux)
        sigma = _numeric_parity(a_sigma_host, cp.asnumpy(b_sigma), (original.count,))
        flux = _numeric_parity(a_flux_host, cp.asnumpy(b_flux), (5,))
        witness_sigma_parity = _numeric_parity(a_sigma_host, cp.asnumpy(witness_sigma), (original.count,))
        witness_flux_parity = _numeric_parity(a_flux_host, cp.asnumpy(witness_flux), (5,))
        a_witness, b_witness = (cp.asnumpy(witnesses[arm]) for arm in ARMS)
        witness = _numeric_parity(a_witness, b_witness, (len(NUMERICAL_WITNESSES),))
        witness.update(
            names=list(NUMERICAL_WITNESSES),
            original=[float(v) if np.isfinite(v) else None for v in a_witness],
            candidate=[float(v) if np.isfinite(v) else None for v in b_witness],
        )
        state_pass = (original_state['frames_checked'] == step + 1
                      and original_state == candidate_state == witnessed_state)
        for audit in (original_state, candidate_state, witnessed_state):
            for name in ('max_telescope_gate_ratio', 'max_transfer_gate_ratio'):
                if not np.isfinite(audit[name]):
                    state_pass = False
                    audit[name] = None
        resolved = bool(np.any(a_sigma_host != 0.))
        return {
            'coarse_step_zero_based': step,
            'local_update_zero_based': 2 * step,
            'first_call': {'original': a_time, 'candidate': b_time},
            'first_call_cold_scope': 'First invocation at each checkpoint, after candidate compilation or cache load.',
            'parity': {
                'all_pass': state_pass and resolved and all(x['all_pass'] for x in (
                    sigma, flux, witness, witness_sigma_parity, witness_flux_parity)),
                'original_sigma_signal_resolved': resolved,
                'sigma': sigma,
                'five_flux_values': flux,
                'audit_state': {'all_pass': state_pass, 'original': original_state, 'candidate': candidate_state,
                                'candidate_with_witness': witnessed_state, 'prior_frames_checked': state[3]},
                'scalar_gate_witnesses': witness,
                'sigma_with_witness': witness_sigma_parity,
                'flux_with_witness': witness_flux_parity,
            },
        }

    def run(self):
        if tuple(sorted(self.snapshots)) != CHECKPOINTS:
            raise RuntimeError('The real closed-sigma snapshots are incomplete')
        cp = self.cp
        if int(cp.cuda.get_current_stream().ptr) != 0:
            raise ValueError('Benchmark sigma on the original legacy default stream')
        samplers = {
            'original': GpuSurface(cp, self.case, self.geom),
            'candidate': ScalarFusedSurface(cp, self.case, self.geom, gate=self._gate),
        }
        rows = []
        for step, snapshot in self.snapshots.items():
            outputs = {arm: self._timed(samplers[arm], snapshot) for arm in ARMS}
            rows.append(self._check(samplers['original'], samplers['candidate'], step, outputs))
        parity_pass = all(row['parity']['all_pass'] for row in rows)
        timing = None
        if parity_pass:
            for row in rows:
                snapshot = self.snapshots[row['coarse_step_zero_based']]
                for _ in range(WARMUPS):
                    for arm in ARMS:
                        self._timed(samplers[arm], snapshot)
                row['pairs'] = []
                for i in range(PAIR_COUNT):
                    order = ARMS if i % 2 == 0 else ARMS[::-1]
                    pair = {arm: self._timed(samplers[arm], snapshot)[0] for arm in order}
                    row['pairs'].append(pair)
            timing = _gate_timing(rows)
        status = 'P55DG_SIGMA_GATE_AB_PRECISION_FAIL'
        if parity_pass:
            status = 'P55DG_SIGMA_GATE_AB_PASS' if timing['all_pass'] else 'P55DG_SIGMA_GATE_AB_NO_GAIN'
        return {
            'status': status,
            'all_pass': bool(parity_pass and timing['all_pass']),
            'parity_pass': parity_pass,
            'kernel_compile_or_cache_load_wall_s': self.kernel_compile_or_cache_load_wall_s,
            'checkpoint_steps_zero_based': list(CHECKPOINTS),
            'snapshot_bytes_in_gpu_memory': sum(
                sum(field.nbytes for field in fields) + incident.nbytes + sum(v.nbytes for v in state[:3])
                for fields, incident, state in self.snapshots.values()
            ),
            'warmup_calls_per_arm_per_checkpoint': WARMUPS if parity_pass else 0,
            'checkpoints': rows,
            'timing': timing,
            'scope': ('Complete device sigma and five flux results and per-frame audit state ready on the '
                      'same stream. Parity and first-call timings precede the warm repetitions. '
                      'Independent prior audit state from the live prefix is rebound outside each timing.'),
        }
