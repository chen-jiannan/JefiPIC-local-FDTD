"""Instrument the unchanged P55EA tiled G4 dispatch used by P55EC."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np

from ea_tiled_query import BATCH, THREADS, sum_tiles, work_mask
from kit import QualityError


STAGES = (
    'setup', 'guards', 'screening', 'rho', 'face_j', 'validation',
    'device_to_host', 'host_to_device', 'final_sync',
)


class _Timers:
    def __init__(self, cp):
        self.cp = cp
        self.host = dict.fromkeys(STAGES, 0.)
        self.events = {name: [] for name in STAGES}

    @contextmanager
    def stage(self, name, cuda=True):
        if cuda:
            begin, end = self.cp.cuda.Event(), self.cp.cuda.Event()
            begin.record()
        t0 = perf_counter()
        yield
        self.host[name] += perf_counter()-t0
        if cuda:
            end.record()
            self.events[name].append((begin, end))

    def cuda_seconds(self):
        return {
            name: sum(self.cp.cuda.get_elapsed_time(begin, end)*1.e-3 for begin, end in intervals)
            for name, intervals in self.events.items()
        }


def profile_g4(operator, points, tick, available, guard):
    """Return the six host fields and timings for one warmed G4 query round trip.

    Points and history are already on the GPU. The caller supplies the same
    live-prefix bounds and availability given to the uninstrumented query.
    """
    cp = operator.cp
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype != cp.float64:
        raise QualityError('G4 profiling requires original FP64 observer positions')
    if available < 0 or available > tick:
        raise QualityError('Invalid G4 history availability for this query')
    clock = tick*operator.dt
    stream = cp.cuda.get_current_stream()
    if stream.ptr != cp.cuda.Stream.null.ptr:
        raise QualityError('The D072 G4 profile requires the original default CUDA stream')
    stream.synchronize()
    timers = _Timers(cp)
    t0 = perf_counter()
    with timers.stage('setup'):
        output = cp.zeros((len(points), 6), dtype=cp.float64)
        invalid = cp.zeros((4, 2), dtype=cp.int64)
        counts = np.zeros((4, 2), dtype=np.int64)

    for i, (tiles, bounds, geom) in enumerate(operator.tables):
        if not len(tiles):
            continue
        axis = i-1
        for first in range(0, len(points), BATCH):
            with timers.stage('guards', cuda=False):
                guard()
            batch = points[first:first+BATCH]
            pairs = len(batch)*len(tiles)
            with timers.stage('screening'):
                mask = cp.empty(pairs, dtype=cp.bool_)
                work_mask[(pairs+255)//256, 256](batch, bounds, clock, mask)
                chosen = cp.flatnonzero(mask)
            counts[i, 0] += pairs
            counts[i, 1] += chosen.size
            if not chosen.size:
                continue
            with timers.stage('rho' if axis < 0 else 'face_j'):
                value = cp.zeros((len(batch), 3), dtype=cp.float64)
                sum_tiles[chosen.size, THREADS](
                    operator.history[i], operator.first[i], operator.last[i],
                    tiles, chosen, batch, *geom, axis, clock, operator.dt,
                    available, value, invalid[i],
                )
                target = output[first:first+len(batch)]
                if axis < 0:
                    target[:, :3] += (np.prod(operator.spacing)/(4*np.pi))*value
                else:
                    scale = operator.spacing[axis]/(4*np.pi)
                    target[:, axis] += scale*value[:, 0]
                    target[:, 3+(axis+1)%3] += scale*value[:, 1]
                    target[:, 3+(axis+2)%3] += scale*value[:, 2]

    with timers.stage('validation'):
        bad = cp.asnumpy(invalid)
        if np.any(bad):
            raise QualityError(f'Unavailable stencil or singular geometry at tick {tick}: {bad.tolist()}')
    with timers.stage('device_to_host'):
        answer = cp.asnumpy(output)
    with timers.stage('validation', cuda=False):
        if not np.isfinite(answer).all():
            raise QualityError('Nonfinite output in unified native query')
    # P55EC uploads the host result before consuming it on the wall or CIC path.
    with timers.stage('host_to_device'):
        device_answer = cp.asarray(answer)
    with timers.stage('final_sync', cuda=False):
        stream.synchronize()
    wall = perf_counter()-t0
    return answer, {
        'wall_seconds': wall,
        'cuda_seconds': timers.cuda_seconds(),
        'host_enqueue_or_sync_seconds': timers.host,
        'tile_counts': counts.tolist(),
        'tile_count_columns': ['candidate_point_tile_pairs', 'selected_point_tile_pairs'],
        'tile_count_layouts': ['rho', 'Jx', 'Jy', 'Jz'],
        'transfer_bytes': {
            'device_to_host': int(answer.nbytes),
            'host_to_device': int(device_answer.nbytes),
            'validation_flags_device_to_host': int(bad.nbytes),
        },
        'scope': (
            'CUDA-event intervals record GPU-stream spans and may include enqueue gaps. '
            'Host calls may wait for work in earlier stages, so device and host seconds '
            'are separate, overlapping views. Transfer bytes exclude internal screening copies. '
            'Round-trip wall time includes instrumentation.'
        ),
    }
