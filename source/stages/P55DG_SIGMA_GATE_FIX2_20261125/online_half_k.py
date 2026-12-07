"""Run the sealed P55DD half-current sampler on the original P55DB Yee clock."""

from hashlib import sha256
from operator import index
from pathlib import Path
from time import perf_counter

import numpy as np

from surface_profile import _elapsed, _event, _stats


FUSED_HALF_K_KERNEL_SHA256 = '878d12bbc374e588f7a1c0592787fe7d88d2f3955719dea5be04da4700da431d'


class OnlineHalfCurrent:
    """Time each actual sampler call while preserving the original default stream."""

    def __init__(self, extractor, *, coarse_steps):
        self.coarse_steps = index(coarse_steps)
        if self.coarse_steps < 2:
            raise ValueError('The half-current timing requires a first pair and steady-state pairs')
        self.cp = extractor.cp
        self.stream = self.cp.cuda.Stream.null
        self.events = []
        self._require_default_stream()
        self.stream.synchronize()

        started = perf_counter()
        source = Path(__file__).with_name('surface_half_k_kernel.py')
        self.kernel_sha256 = sha256(source.read_bytes()).hexdigest()
        if self.kernel_sha256 != FUSED_HALF_K_KERNEL_SHA256:
            raise ValueError('The fused half-current source differs from the sealed P55DD kernel')
        from surface_half_k_kernel import FusedHalfCurrent

        self.sampler = FusedHalfCurrent(extractor)
        self.face_rows = [int(face.stop - face.start) for face in extractor.slices]
        plan = self.cp.asnumpy(self.sampler.plan)
        normals = self.cp.asnumpy(self.sampler.normals)
        if (plan.shape != (9, self.sampler.count) or plan.dtype != np.int32
                or normals.shape != (self.sampler.count, 3) or normals.dtype != np.float64):
            raise ValueError('The fused half-current plan does not cover the original FP64 Yee surface')
        self.axis_rows = np.bincount(plan[0], minlength=3).tolist()
        if (len(self.axis_rows) != 3 or self.axis_rows != [
            self.face_rows[2 * axis] + self.face_rows[2 * axis + 1] for axis in range(3)
        ]):
            raise ValueError('The fused gather plan does not match the registered axis counts')
        self.plan_sha256 = sha256(plan.astype('<i4', copy=False).tobytes(order='C')).hexdigest()
        self.normals_sha256 = sha256(normals.astype('<f8', copy=False).tobytes(order='C')).hexdigest()
        self.stream.synchronize()
        self.plan_prepare_wall_s = perf_counter() - started

        started = perf_counter()
        self.sampler.kernel.compile()
        self.stream.synchronize()
        self.kernel_compile_or_cache_load_wall_s = perf_counter() - started

    def _require_default_stream(self):
        if int(self.cp.cuda.get_current_stream().ptr) != 0:
            raise RuntimeError('The fused half-current sampler requires the original legacy default CUDA stream')

    def sample(self, local_tick, fields):
        tick = index(local_tick)
        if tick != len(self.events) or not 0 <= tick < 2 * self.coarse_steps:
            raise RuntimeError(f'Fused half-current sampling arrived on an unexpected Yee update {tick}')
        self._require_default_stream()
        began = _event(self.cp)
        values = self.sampler(fields)
        self.events.append((began, _event(self.cp)))
        if values.shape != (self.sampler.count, 3) or values.dtype != np.float64:
            raise ValueError('The fused half-current sample lost the original FP64 surface shape')
        return values

    def finish(self):
        """Return one event interval per actual call and a warm summary by phase."""
        if len(self.events) != 2 * self.coarse_steps:
            raise RuntimeError('Incomplete fused half-current coverage of the original Yee clock')
        self._require_default_stream()
        self.stream.synchronize()
        elapsed = np.asarray([_elapsed(self.cp, *events) for events in self.events], dtype=np.float64)
        if not np.isfinite(elapsed).all() or np.any(elapsed <= 0.):
            raise ValueError('Invalid online half-current CUDA event interval')
        even, odd = elapsed[::2], elapsed[1::2]
        return elapsed, {
            'status': 'P55DE_ONLINE_HALF_K_COMPLETE',
            'kernel_sha256': self.kernel_sha256,
            'coarse_steps': self.coarse_steps,
            'even_half_steps': int(len(even)),
            'odd_half_steps': int(len(odd)),
            'candidate_half_steps': int(elapsed.size),
            'fallback_half_steps': 0,
            'surface_rows': self.sampler.count,
            'surface_rows_by_face': self.face_rows,
            'surface_rows_by_axis': self.axis_rows,
            'magnetic_Yee_shapes': [list(map(int, shape)) for shape in self.sampler.b_shapes],
            'gather_plan_sha256_i32_le': self.plan_sha256,
            'normals_sha256_f64_le': self.normals_sha256,
            'plan_prepare_wall_s': self.plan_prepare_wall_s,
            'kernel_compile_or_cache_load_wall_s': self.kernel_compile_or_cache_load_wall_s,
            'first_live_even_CUDA_event_s': float(even[0]),
            'first_live_odd_CUDA_event_s': float(odd[0]),
            'steady_first_coarse_step': 1,
            'steady_even_CUDA_event_s': _stats(even[1:]),
            'steady_odd_CUDA_event_s': _stats(odd[1:]),
            'steady_paired_CUDA_event_s': _stats(even[1:] + odd[1:]),
            'clock_scope': 'Exactly two fused sampling calls per coarse step. The terminal probe-only update '
                           'has no surface sampling call. Every interval is on the original legacy default stream.',
            'timing_scope': 'The compile or cache load is requested and synchronized before the first live call. '
                            'The first actual even and odd events are recorded separately and excluded from steady '
                            'summaries. Device events can include host enqueue gaps.',
        }
