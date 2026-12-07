"""Evaluate the original G4 incident field with cached face-current weights."""

from time import perf_counter

import numpy as np
from numba import cuda, float64

from dz_face_integrals import center_relative, rectangle
from ea_tiled_query import BATCH, THREADS, sum_tiles, work_mask
from g4_profile import _Timers
from kit import QualityError


@cuda.jit(device=True, inline=True)
def relative_key(source_lattice, observer_lattice, sid, observer, axis, key_map):
    """Use exact integer displacements on the audited common lattice."""
    x = observer_lattice[observer,0]-source_lattice[sid,0]
    y = observer_lattice[observer,1]-source_lattice[sid,1]
    z = observer_lattice[observer,2]-source_lattice[sid,2]
    if axis == 0:
        n,u,v = abs(x),y,z
    elif axis == 1:
        n,u,v = abs(y),z,x
    else:
        n,u,v = abs(z),x,y
    if n >= key_map.shape[0] or abs(u) >= key_map.shape[1] or abs(v) >= key_map.shape[2]:
        return -1,u,v
    return key_map[n,abs(u),abs(v)],u,v


@cuda.jit(device=True, inline=True)
def frozen_fallback(history, first, last, sid, observer, points,
                    ny, nz, lx, ly, lz, hx, hy, hz, axis, clock, dt, available, bad, values):
    x,y,z = center_relative(sid,ny,nz,lx,ly,lz,hx,hy,hz,points,observer,axis)
    if axis == 0:
        rectangle(history,sid,abs(x),y,z,hy,hz,clock,dt,available,first[sid],last[sid],4,bad,values)
    elif axis == 1:
        rectangle(history,sid,abs(y),z,x,hz,hx,clock,dt,available,first[sid],last[sid],4,bad,values)
    else:
        rectangle(history,sid,abs(z),x,y,hx,hy,clock,dt,available,first[sid],last[sid],4,bad,values)


@cuda.jit(device=True, inline=True)
def accumulate_taps(history, sid, interval_start, shell_start, shell_stop, weights, tick, values):
    # In radial shell k, a natural-clock J/derivative stencil uses rows
    # tick-k, tick-k+1 and tick-k+2. Retain the two shared rows in registers
    # when increasing k moves the stencil one row backward.
    row = tick-shell_start
    older = history[row,sid]
    middle = history[row+1,sid]
    newest = history[row+2,sid]
    for idx in range(shell_stop-shell_start):
        entry = interval_start+idx
        if older != 0. or middle != 0. or newest != 0.:
            for comp in range(3):
                values[comp] += (newest*weights[entry,0,comp] +
                                 middle*weights[entry,1,comp] +
                                 older*weights[entry,2,comp])
        if idx+1 < shell_stop-shell_start:
            newest,middle = middle,older
            row -= 1
            older = history[row,sid]


@cuda.jit
def sum_cached_tiles(history, first, last, tiles, pairs, points,
                     ny, nz, lx, ly, lz, hx, hy, hz, axis, clock, dt, tick, available,
                     source_lattice, observer_lattice, key_map, offsets, first_shell, weights,
                     safe, output, invalid, fallback_pairs):
    block_id,lane = cuda.blockIdx.x,cuda.threadIdx.x
    pair = pairs[block_id]
    observer,tile = pair//tiles.shape[0],pair%tiles.shape[0]
    sid = tiles[tile,lane]
    values = cuda.local.array(3,dtype=float64)
    for i in range(3):
        values[i] = 0.
    if sid >= 0 and first[sid] <= last[sid]:
        key,u,v = relative_key(source_lattice,observer_lattice,sid,observer,axis,key_map)
        fallback = key < 0
        if not fallback:
            fallback = not safe[key]
        if not fallback:
            start,end = offsets[key],offsets[key+1]
            shell0 = int(first_shell[key])
            # At integer t, the arriving wave clips at a cached knot.
            # A second clip removes stencils known exactly zero from the
            # prefix's per-source history bounds.
            reached = min(shell0+end-start,tick+1)
            # If any arriving stencil can require an unavailable row, let
            # the original rectangle apply its unchanged causal audit.
            fallback = reached > shell0 and (
                tick-shell0+2 > available or tick-shell0+2 >= history.shape[0]-1)
            if not fallback:
                lo = max(shell0,tick-int(last[sid]))
                hi = min(reached,tick-int(first[sid])+3)
                if lo < hi:
                    accumulate_taps(history,sid,start+lo-shell0,lo,hi,weights,tick,values)
                    if v < 0:
                        values[1] = -values[1]
                    if u < 0:
                        values[2] = -values[2]
        if fallback:
            cuda.atomic.add(fallback_pairs,0,1)
            frozen_fallback(history,first,last,sid,observer,points,
                            ny,nz,lx,ly,lz,hx,hy,hz,axis,clock,dt,available,invalid,values)

    # Keep the original tile reduction and compact output order.
    partials = cuda.shared.array((3,THREADS),dtype=float64)
    for i in range(3):
        partials[i,lane] = values[i]
    cuda.syncthreads()
    stride = THREADS//2
    while stride:
        if lane < stride:
            for i in range(3):
                partials[i,lane] += partials[i,lane+stride]
        cuda.syncthreads()
        stride //= 2
    if lane == 0:
        for i in range(3):
            if partials[i,0] != 0.:
                cuda.atomic.add(output,(observer,i),partials[i,0])


def profile_cached_g4(operator, points, tick, available, guard, cache, index, point_lattice):
    """Run one synchronized G4 query with a shared wall/CIC current cache.

    The original work mask, rho kernel, GPU reductions and transfer path are
    retained. Only the face integrand's evaluation visits cached lag weights.
    """
    cp = operator.cp
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype != cp.float64
            or point_lattice.shape != points.shape or point_lattice.dtype != cp.int32):
        raise QualityError('Cached query requires audited observer lattice coordinates')
    if int(tick) != tick or int(available) != available or not 0 <= available <= tick:
        raise QualityError('Cached query requires a committed integer-clock prefix')
    tick,available = int(tick),int(available)
    stream = cp.cuda.get_current_stream()
    if stream.ptr != cp.cuda.Stream.null.ptr:
        raise QualityError('The D072 G4 cache requires the original default CUDA stream')
    stream.synchronize()
    timers = _Timers(cp)
    clock = tick*operator.dt
    t0 = perf_counter()
    with timers.stage('setup'):
        output = cp.zeros((len(points),6),dtype=cp.float64)
        invalid = cp.zeros((4,2),dtype=cp.int64)
        fallback = cp.zeros((3,1),dtype=cp.int64)
        counts = np.zeros((4,2),dtype=np.int64)

    for layout,(tiles,bounds,geom) in enumerate(operator.tables):
        if not len(tiles):
            continue
        axis = layout-1
        for first in range(0,len(points),BATCH):
            with timers.stage('guards',cuda=False):
                guard()
            batch = points[first:first+BATCH]
            pairs = len(batch)*len(tiles)
            with timers.stage('screening'):
                mask = cp.empty(pairs,dtype=cp.bool_)
                work_mask[(pairs+255)//256,256](batch,bounds,clock,mask)
                chosen = cp.flatnonzero(mask)
            counts[layout,0] += pairs
            counts[layout,1] += chosen.size
            if not chosen.size:
                continue
            with timers.stage('rho' if axis < 0 else 'face_j'):
                value = cp.zeros((len(batch),3),dtype=cp.float64)
                base = (operator.history[layout],operator.first[layout],operator.last[layout],
                        tiles,chosen,batch,*geom,axis,clock,operator.dt)
                if axis < 0:
                    sum_tiles[chosen.size,THREADS](*base,available,value,invalid[layout])
                else:
                    sum_cached_tiles[chosen.size,THREADS](
                        *base,tick,available,index.source_lattice[axis],point_lattice[first:first+BATCH],
                        index.key_map[axis],cache['offsets'],cache['first_shell'],cache['weights'],
                        cache['safe'],value,invalid[layout],fallback[axis])
                target = output[first:first+len(batch)]
                if axis < 0:
                    target[:,:3] += (np.prod(operator.spacing)/(4*np.pi))*value
                else:
                    scale = operator.spacing[axis]/(4*np.pi)
                    target[:,axis] += scale*value[:,0]
                    target[:,3+(axis+1)%3] += scale*value[:,1]
                    target[:,3+(axis+2)%3] += scale*value[:,2]

    with timers.stage('validation'):
        bad = cp.asnumpy(invalid)
        uncached = cp.asnumpy(fallback[:,0])
        if np.any(bad):
            raise QualityError(f'Unavailable stencil or singular geometry at tick {tick}: {bad.tolist()}')
    with timers.stage('device_to_host'):
        answer = cp.asnumpy(output)
    with timers.stage('validation',cuda=False):
        if not np.isfinite(answer).all():
            raise QualityError('Nonfinite cached G4 result')
    with timers.stage('host_to_device'):
        device_answer = cp.asarray(answer)
    with timers.stage('final_sync',cuda=False):
        stream.synchronize()
    return answer, {
        'wall_seconds': perf_counter()-t0,
        'cuda_seconds': timers.cuda_seconds(),
        'host_enqueue_or_sync_seconds': timers.host,
        'tile_counts': counts.tolist(),
        'tile_count_columns': ['candidate_point_tile_pairs','selected_point_tile_pairs'],
        'tile_count_layouts': ['rho','Jx','Jy','Jz'],
        'uncached_fallback_pairs_by_axis': uncached.tolist(),
        'transfer_bytes': {
            'device_to_host': int(answer.nbytes),
            'host_to_device': int(device_answer.nbytes),
            'validation_flags_device_to_host': int(bad.nbytes+uncached.nbytes),
        },
        'scope': (
            'Original EA screening, rho and device round trip. Cached FP64 face-J linear weights on '
            'the original natural clocks. The frozen rectangle is the fallback for unregistered, '
            'singular or unavailable stencils. GPU and host intervals can overlap.'
        ),
    }
