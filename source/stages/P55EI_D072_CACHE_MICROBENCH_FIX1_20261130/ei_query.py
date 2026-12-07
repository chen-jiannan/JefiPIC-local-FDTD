"""Compare cached G4 dispatches with the P55EH query inputs and scope."""

from contextlib import contextmanager, nullcontext
from time import perf_counter

import numpy as np

from cache_eval import sum_cached_tiles
from ea_tiled_query import BATCH, THREADS, sum_tiles, work_mask
from ei_fallback import sum_block_count, sum_cache_only, sum_fallback_only, sum_folded, sum_no_count
from kit import QualityError


FULL_ARMS = ('BASELINE', 'BLOCK_COUNT', 'FOLDED')
DIAGNOSTIC_ARMS = ('NO_COUNT', 'CACHE_ONLY', 'FALLBACK_ONLY')
KERNELS = {
    'BASELINE': sum_cached_tiles,
    'BLOCK_COUNT': sum_block_count,
    'FOLDED': sum_folded,
    'NO_COUNT': sum_no_count,
    'CACHE_ONLY': sum_cache_only,
    'FALLBACK_ONLY': sum_fallback_only,
}
STAGES = ('setup', 'guards', 'screening', 'assemble', 'rho', 'face_j',
          'validation', 'device_to_host', 'host_to_device', 'final_sync')


class Timers:
    """Record overlapping host spans and serialized-default-stream event spans."""

    def __init__(self, cp):
        self.cp = cp
        self.host = dict.fromkeys(STAGES, 0.)
        self.events = {key: [] for key in STAGES}

    @contextmanager
    def stage(self, name, gpu=True):
        if gpu:
            before, after = self.cp.cuda.Event(), self.cp.cuda.Event()
            before.record()
        wall = perf_counter()
        yield
        self.host[name] += perf_counter()-wall
        if gpu:
            after.record()
            self.events[name].append((before, after))

    def cuda_seconds(self):
        return {name: sum(self.cp.cuda.get_elapsed_time(a, b)*1e-3 for a, b in pairs)
                for name, pairs in self.events.items()}


def run_query(operator, index, cache, points, lattice, tick, available, guard, *,
              arm='BASELINE', folded=None, profile=False):
    """Query unchanged wall/CIC coordinates with a shared FP64 cache.

    All arms use the same screening, quadrature clock, rho/assembly path,
    host readback and caller upload. Split-face diagnostic arms return only
    one part of face-J and must never supply fields to physics. Event profiles
    are for attribution; time the complete uninstrumented arms separately.
    """
    cp = operator.cp
    if arm not in KERNELS or (arm == 'FOLDED' and folded is None):
        raise ValueError(f'Unrecognized or uninitialized P55EI query variant: {arm}')
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or points.shape != lattice.shape or points.dtype != cp.float64
            or lattice.dtype != cp.int32):
        raise QualityError('Expected original FP64 registered wall or active CIC coordinates')
    if int(tick) != tick or int(available) != available or not 0 <= available <= tick:
        raise QualityError('Query requires an integer fine time and a causally available prefix')
    tick, available = int(tick), int(available)
    stream = cp.cuda.get_current_stream()
    if stream.ptr != cp.cuda.Stream.null.ptr:
        raise QualityError('P55EI must use the original default CUDA stream')
    stream.synchronize()
    timers = Timers(cp) if profile else None
    stage = timers.stage if profile else lambda *_: nullcontext()
    kernel = KERNELS[arm]
    extra = (folded,) if arm == 'FOLDED' else ()
    clock = tick*operator.dt
    started = perf_counter()
    with stage('setup'):
        output = cp.zeros((len(points), 6), dtype=cp.float64)
        flags = cp.zeros((7, 2), dtype=cp.int64)
        counts = np.zeros((4, 2), dtype=np.int64)
        rho_scale = np.prod(operator.spacing)/(4*np.pi)
        face_scales = operator.spacing/(4*np.pi)

    for layout, (tiles, bounds, geom) in enumerate(operator.tables):
        if not len(tiles):
            continue
        axis = layout-1
        for offset in range(0, len(points), BATCH):
            with stage('guards', False):
                guard()
            batch = points[offset:offset+BATCH]
            n_pairs = len(batch)*len(tiles)
            with stage('screening'):
                mask = cp.empty(n_pairs, dtype=cp.bool_)
                work_mask[(n_pairs+255)//256, 256](batch, bounds, clock, mask)
                picked = cp.flatnonzero(mask)
            counts[layout] += n_pairs, picked.size
            if not picked.size:
                continue

            with stage('setup'):
                values = cp.zeros((len(batch), 3), dtype=cp.float64)
            source = (operator.history[layout], operator.first[layout], operator.last[layout],
                      tiles, picked, batch, *geom, axis, clock, operator.dt)
            target = output[offset:offset+len(batch)]
            if axis < 0:
                with stage('rho'):
                    sum_tiles[picked.size, THREADS](*source, available, values, flags[layout])
                with stage('assemble'):
                    target[:, :3] += rho_scale*values
            else:
                with stage('face_j'):
                    kernel[picked.size, THREADS](
                        *source, tick, available, index.source_lattice[axis], lattice[offset:offset+BATCH],
                        index.key_map[axis], cache['offsets'], cache['first_shell'], cache['weights'],
                        cache['safe'], values, flags[layout], flags[axis+4, :1], *extra)
                with stage('assemble'):
                    scale = face_scales[axis]
                    target[:, axis] += scale*values[:, 0]
                    target[:, 3+(axis+1)%3] += scale*values[:, 1]
                    target[:, 3+(axis+2)%3] += scale*values[:, 2]

    with stage('validation'):
        state = cp.asnumpy(flags)
        if np.any(state[:4]):
            raise QualityError(f'Unavailable or singular {arm} G4 stencil: '
                               f'tick={tick}, available={available}, flags={state[:4].tolist()}')
    with stage('device_to_host'):
        answer = cp.asnumpy(output)
    with stage('validation', False):
        if not np.isfinite(answer).all():
            raise QualityError(f'Nonfinite {arm} query result at fine tick {tick}')
    # The P55EH caller uploads the assembled result to the GPU before use.
    with stage('host_to_device'):
        device_answer = cp.asarray(answer)
    with stage('final_sync', False):
        stream.synchronize()
    wall = perf_counter()-started

    if arm in FULL_ARMS:
        qualification = 'FULL_FIELDS_AND_ORIGINAL_FALLBACK_COUNTS'
    elif arm == 'NO_COUNT':
        qualification = 'DIAGNOSTIC_FULL_FIELDS_WITH_COUNTER_DISABLED'
    else:
        qualification = 'DIAGNOSTIC_PARTIAL_FACE_J_PLUS_ORIGINAL_RHO'
    return answer, dict(
        arm=arm, qualification=qualification, fine_tick=tick, available_fine_tick=available,
        wall_s=wall, instrumented=bool(profile), tile_counts=counts.tolist(),
        tile_count_layouts=('rho', 'Jx', 'Jy', 'Jz'),
        tile_count_columns=('candidate_point_tile_pairs', 'selected_point_tile_pairs'),
        fallback_pairs_Jx_Jy_Jz=state[4:, 0].tolist() if arm in FULL_ARMS else None,
        cuda_seconds=timers.cuda_seconds() if profile else None,
        host_enqueue_or_sync_seconds=timers.host if profile else None,
        transfer_bytes=dict(device_to_host=int(answer.nbytes), host_to_device=int(device_answer.nbytes),
                            validation_flags_device_to_host=int(state.nbytes)),
        timing_scope=('Includes synchronized original field round-trip and small flag readback. '
                      'Instrumented face_j spans are separate experiments; selective dispatches '
                      'change warp work and their spans cannot be summed into total query time.'),
    )
