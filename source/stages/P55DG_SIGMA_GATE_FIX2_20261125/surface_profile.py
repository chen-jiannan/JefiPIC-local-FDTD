"""Profile the original surface path and test a fused half-step K only if warranted."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np

from comparison import NORMALIZED_FIELD_ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE
from face_interop_ab import FACE_NAMES, MIN_PAIRED_WINS, MIN_WALL_SAVING_FRACTION, REPEAT_COUNT


PROFILE_COARSE_STEPS = 128
CHECKPOINT_COARSE_STEPS = (63, 95, 127)
EVEN_STAGES = ('even_half_K', 'closed_sigma_with_audit', 'legacy_sigma_and_aggregates')
ODD_STAGES = ('odd_half_K', 'finalize_K', 'publication_pack')
STAGES = EVEN_STAGES + ODD_STAGES
TIMING_COLUMNS = ('half_K_pair_CUDA_event_s', 'finish_K_CUDA_event_s',
                  'pair_and_finish_output_ready_wall_s')
ARMS = ('original', 'candidate')


def _event(cp):
    event = cp.cuda.Event()
    event.record()
    return event


def _elapsed(cp, start, stop):
    return float(cp.cuda.get_elapsed_time(start, stop)) / 1000.


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any(values < 0.):
        raise ValueError('Expected finite nonnegative surface timings')
    return {
        'calls': int(len(values)), 'sum_s': float(values.sum()),
        'median_s': float(np.median(values)), 'p95_s': float(np.percentile(values, 95)),
    }


def _field_parity(extractor, original, candidate):
    cp = extractor.cp
    original = cp.asnumpy(original)
    candidate = cp.asnumpy(candidate)
    expected = (extractor.count, 3)
    if (original.shape != expected or candidate.shape != expected
            or original.dtype != np.float64 or candidate.dtype != np.float64):
        raise ValueError('Expected original FP64 K on every registered surface point')
    rows = []
    for name, face in zip(FACE_NAMES, extractor.slices):
        old, new = original[face], candidate[face]
        with np.errstate(over='ignore', invalid='ignore'):
            delta = np.abs(new - old)
            ratio = delta / (NORMALIZED_FIELD_ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(old))
        finite = bool(np.isfinite(old).all() and np.isfinite(new).all() and np.isfinite(ratio).all())
        rows.append({
            'face': name, 'points': int(len(old)), 'compared_scalar_count': int(old.size),
            'finite': finite, 'all_pass': bool(finite and np.all(ratio <= 1.)),
            'max_abs_reference_normalized_by_component': np.abs(old).max(axis=0).tolist() if finite else None,
            'max_abs_difference_normalized_by_component': delta.max(axis=0).tolist() if finite else None,
            'max_over_allowance_by_component': ratio.max(axis=0).tolist() if finite else None,
        })
    return {
        'all_pass': all(row['all_pass'] for row in rows),
        'nonzero_reference_resolved': bool(np.any(original != 0.)),
        'compared_scalar_count': int(original.size),
        'components': ['Kx', 'Ky', 'Kz'],
        'faces': rows,
    }


def _evaluate(extractor, sample, snapshots):
    incident, even_fields, odd_fields = snapshots
    first = sample(even_fields)
    second = sample(odd_fields)
    return first, second, extractor.finish_current(incident, first, second)


def _timed(extractor, sample, snapshots):
    cp = extractor.cp
    incident, even_fields, odd_fields = snapshots
    stream = cp.cuda.Stream.null
    stream.synchronize()
    started = perf_counter()
    begin = _event(cp)
    first = sample(even_fields)
    second = sample(odd_fields)
    half_end = _event(cp)
    current = extractor.finish_current(incident, first, second)
    finish = _event(cp)
    stream.synchronize()
    wall = perf_counter() - started
    if current.shape != (extractor.count, 3) or current.dtype != np.float64:
        raise ValueError('Timed K sampling lost the original surface layout or precision')
    result = [_elapsed(cp, begin, half_end), _elapsed(cp, half_end, finish), wall]
    if not np.isfinite(result).all() or min(result) <= 0.:
        raise ValueError('Expected positive paired half-K timing intervals')
    return result


def _fusion_gate(rows, profile):
    timed = {
        arm: np.asarray([row['timing'][f'{arm}_s'] for row in rows], dtype=np.float64)
        for arm in ARMS
    }
    expected = (len(CHECKPOINT_COARSE_STEPS), REPEAT_COUNT, len(TIMING_COLUMNS))
    if any(samples.shape != expected or not np.isfinite(samples).all() or np.any(samples <= 0.)
           for samples in timed.values()):
        raise ValueError('Missing complete finite half-K paired timing records')
    old, new = (timed[arm] for arm in ARMS)
    old_median, new_median = (np.median(samples, axis=1).sum(axis=0) for samples in (old, new))
    old_pairs, new_pairs = (samples.sum(axis=0) for samples in (old, new))
    savings = 1. - new_median / old_median
    wins = np.count_nonzero(new_pairs < old_pairs, axis=0)
    sampling_gain = bool(savings[0] >= MIN_WALL_SAVING_FRACTION and wins[0] >= MIN_PAIRED_WINS)
    output_gain = bool(savings[2] > 0. and wins[2] >= MIN_PAIRED_WINS)
    share = profile['warm_half_K_share_of_measured_surface_extraction']
    return {
        'all_pass': sampling_gain and output_gain,
        'half_K_sampling_gain_pass': sampling_gain, 'full_K_output_ready_gain_pass': output_gain,
        'min_half_K_saving_fraction': MIN_WALL_SAVING_FRACTION, 'min_paired_wins': MIN_PAIRED_WINS,
        'paired_repeats': REPEAT_COUNT, 'timing_columns': list(TIMING_COLUMNS),
        'sum_checkpoint_medians_original_s': old_median.tolist(),
        'sum_checkpoint_medians_candidate_s': new_median.tolist(),
        'saving_fraction_by_column': savings.tolist(), 'paired_wins_by_column': wins.tolist(),
        'modeled_warm_surface_extraction_saving_fraction': float(share * savings[0]),
        'model_scope': 'Product of the measured short-prefix half-K share and paired half-K gain. '
                       'Assumes all other profiled extraction stays unchanged. No online fused time measured.',
    }


class SurfaceExtractProfile:
    """Keep disjoint timers around the live extraction, then audit shadow outputs."""

    def __init__(self, cp, extractor):
        self.cp = cp
        self.extractor = extractor
        self.events = {stage: [] for stage in STAGES}
        self.stored = {}

    @contextmanager
    def measure(self, stage, local_tick):
        expected_parity = 0 if stage in EVEN_STAGES else 1
        if stage not in self.events or local_tick != 2 * len(self.events[stage]) + expected_parity:
            raise ValueError(f'Unexpected surface profiling clock for {stage} at local update {local_tick}')
        begin = _event(self.cp)
        yield
        self.events[stage].append((begin, _event(self.cp)))

    def keep_snapshot(self, local_tick, fields, incident=None):
        coarse_step, parity = divmod(local_tick, 2)
        if coarse_step not in CHECKPOINT_COARSE_STEPS:
            return
        if (coarse_step, parity) in self.stored or (incident is None) != bool(parity):
            raise ValueError('Invalid retained even/odd Yee sampling clock or incident data')
        magnetic = tuple(fields[3:])
        if tuple(x.shape for x in magnetic) != self.extractor.b_shapes or any(
                field.dtype != np.float64 for field in magnetic):
            raise ValueError('Retained magnetic fields must use the native staggered Yee layout and FP64')
        copied_fields = (None, None, None, *(field.copy(order='C') for field in magnetic))
        self.stored[(coarse_step, parity)] = (None if incident is None else incident.copy(order='C'), copied_fields)

    def _profile_record(self):
        if int(self.cp.cuda.get_current_stream().ptr) != 0:
            raise ValueError('Surface profiling requires the original legacy default stream')
        self.cp.cuda.Stream.null.synchronize()
        if any(len(events) != PROFILE_COARSE_STEPS for events in self.events.values()):
            raise ValueError('Surface profile must cover 128 calls at each stage on its original Yee clock')
        if set(self.stored) != {(step, p) for step in CHECKPOINT_COARSE_STEPS for p in (0, 1)}:
            raise ValueError('Saved short-prefix Yee checkpoints are incomplete')
        raw = {stage: [_elapsed(self.cp, *events) for events in calls] for stage, calls in self.events.items()}
        by_stage = {stage: {'all': _stats(values), 'warm': _stats(values[1:])} for stage, values in raw.items()}
        half = by_stage['even_half_K']['warm']['sum_s'] + by_stage['odd_half_K']['warm']['sum_s']
        groups = {'half_K_pair': half, **{stage: by_stage[stage]['warm']['sum_s']
                                         for stage in STAGES if not stage.endswith('half_K')}}
        total = sum(groups.values())
        if total <= 0.:
            raise ValueError('Timed extraction did not resolve any device work')
        dominant = half > max(value for name, value in groups.items() if name != 'half_K_pair')
        snapshots_bytes = sum((0 if incident is None else incident.nbytes) +
                              sum(field.nbytes for field in fields[3:])
                              for incident, fields in self.stored.values())
        return {
            'status': 'P55DD_HALF_K_FUSION_PENDING' if dominant else 'P55DD_NO_HALF_K_BOTTLENECK',
            'profile_complete': True, 'coarse_steps': PROFILE_COARSE_STEPS,
            'local_updates': 2 * PROFILE_COARSE_STEPS,
            'warm_first_retained_coarse_step': 1,
            'checkpoint_coarse_steps_zero_based': list(CHECKPOINT_COARSE_STEPS),
            'checkpoint_local_updates_zero_based': [[2 * n, 2 * n + 1] for n in CHECKPOINT_COARSE_STEPS],
            'retained_device_checkpoint_bytes': int(snapshots_bytes),
            'surface_stage_timing': by_stage, 'raw_per_stage_CUDA_event_s': raw,
            'warm_groups_CUDA_event_s': groups, 'warm_measured_surface_extraction_CUDA_event_s': total,
            'warm_half_K_share_of_measured_surface_extraction': half / total,
            'half_K_largest_profiled_group': dominant, 'fusion_tested': False, 'fusion_gate': None,
            'fusion_checkpoints': [], 'new_online_fused_updates': 0,
            'fusion_timing_columns': list(TIMING_COLUMNS),
            'absolute_floor_normalized': NORMALIZED_FIELD_ABSOLUTE_TOLERANCE,
            'relative_tolerance': RELATIVE_TOLERANCE,
            'timing_scope': 'Nonoverlapping CUDA-event intervals on the original default stream. '
                            'Online calls preserve the original flux audit; the warm view omits the first '
                            'even/odd pair. Copies, transfers to host, mapper and paired shadow tests '
                            'are outside the online stage intervals.',
        }

    def finish(self, *, save_report=None, allow_fusion=True):
        record = self._profile_record()
        if not allow_fusion:
            record['status'] = 'P55DD_PREFIX_PARITY_FAILED'
        if save_report is not None:
            save_report(record)
        if not allow_fusion or not record['half_K_largest_profiled_group']:
            self.stored.clear()
            return record

        from surface_half_k_kernel import FusedHalfCurrent

        fused = FusedHalfCurrent(self.extractor)
        samplers = {'original': self.extractor.sample_half_current, 'candidate': fused}
        record['fusion_tested'] = True
        for step in CHECKPOINT_COARSE_STEPS:
            incident, even_fields = self.stored[(step, 0)]
            _, odd_fields = self.stored[(step, 1)]
            snapshots = (incident, even_fields, odd_fields)
            row = {
                'coarse_step_zero_based': step, 'local_updates_zero_based': [2 * step, 2 * step + 1],
                'first_pair_with_finish_s': {arm: _timed(self.extractor, samplers[arm], snapshots) for arm in ARMS},
            }
            record['fusion_checkpoints'].append(row)
            original, candidate = (_evaluate(self.extractor, samplers[arm], snapshots) for arm in ARMS)
            fields = {
                name: _field_parity(self.extractor, old, new)
                for name, old, new in zip(('even_half_K', 'odd_half_K', 'final_K'), original, candidate)
            }
            row['parity'] = fields
            if not all(check['all_pass'] for check in fields.values()):
                record['status'] = 'P55DD_HALF_K_FUSION_PRECISION_FAIL'
                break
            if not all(check['nonzero_reference_resolved'] for check in fields.values()):
                record['status'] = 'P55DD_HALF_K_SIGNAL_UNRESOLVED'
                break
            pairs = {arm: [] for arm in ARMS}
            for i in range(REPEAT_COUNT):
                for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                    pairs[arm].append(_timed(self.extractor, samplers[arm], snapshots))
            row['timing'] = {f'{arm}_s': pairs[arm] for arm in ARMS}
            if save_report is not None:
                save_report(record)
        else:
            gate = _fusion_gate(record['fusion_checkpoints'], record)
            record.update(fusion_gate=gate, status='P55DD_HALF_K_FUSION_PASS' if gate['all_pass']
                          else 'P55DD_NO_MEASURED_HALF_K_FUSION_BENEFIT')
        self.stored.clear()
        if save_report is not None:
            save_report(record)
        return record
