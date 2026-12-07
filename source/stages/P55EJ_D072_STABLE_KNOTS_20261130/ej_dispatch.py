"""Audit the unchanged G4 fallback decisions and measure their marginal cost."""

from contextlib import nullcontext
from time import perf_counter

import numpy as np
from numba import cuda, float64, int32

from cache_eval import accumulate_taps, frozen_fallback, relative_key
from ea_tiled_query import BATCH, THREADS, sum_tiles, work_mask
from ei_fallback import _reflect_tangents, sum_block_count, sum_folded
from ei_query import Timers, run_query
from kit import QualityError


REASON_NAMES = ('key_missing', 'template_unsafe', 'history_unavailable')
NO_REASON = 0
MISSING_KEY = 1
UNSAFE_TEMPLATE = 2
UNAVAILABLE_HISTORY = 3
DIAGNOSTIC_MODES = {
    'reasons': (True, NO_REASON),
    'diag_full': (False, NO_REASON),
    'no_miss': (False, MISSING_KEY),
    'no_unsafe': (False, UNSAFE_TEMPLATE),
    'no_available': (False, UNAVAILABLE_HISTORY),
}


@cuda.jit(device=True, inline=True)
def classify(history, first, last, sid, observer, axis, tick, available,
             source_lattice, observer_lattice, key_map, offsets, first_shell, safe):
    """Return the first fallback in precisely the P55EI order, or a legal shell range."""
    key,u,v = relative_key(source_lattice, observer_lattice, sid, observer, axis, key_map)
    if key < 0:
        return MISSING_KEY,0,0,0,u,v
    if not safe[key]:
        return UNSAFE_TEMPLATE,0,0,0,u,v
    start,end = offsets[key],offsets[key+1]
    shell0 = int(first_shell[key])
    reached = min(shell0+end-start,tick+1)
    if reached > shell0 and (tick-shell0+2 > available or tick-shell0+2 >= history.shape[0]-1):
        return UNAVAILABLE_HISTORY,0,0,0,u,v
    lo = max(shell0,tick-int(last[sid]))
    hi = min(reached,tick-int(first[sid])+3)
    return NO_REASON,start+lo-shell0,lo,hi,u,v


@cuda.jit
def sum_classified(history, first, last, tiles, pairs, points,
                   ny, nz, lx, ly, lz, hx, hy, hz, axis, clock, dt, tick, available,
                   source_lattice, observer_lattice, key_map, offsets, first_shell, weights,
                   safe, output, invalid, breakdown, tally, omit):
    """Full-output reason audit and controlled omission of one fallback path for timing."""
    lane = cuda.threadIdx.x
    pair = pairs[cuda.blockIdx.x]
    observer,tile = pair//tiles.shape[0],pair%tiles.shape[0]
    sid = tiles[tile,lane]
    values = cuda.local.array(3,dtype=float64)
    for component in range(3):
        values[component] = 0.
    reason = NO_REASON
    if sid >= 0 and first[sid] <= last[sid]:
        reason,start,lo,hi,u,v = classify(
            history,first,last,sid,observer,axis,tick,available,
            source_lattice,observer_lattice,key_map,offsets,first_shell,safe)
        if reason != NO_REASON:
            if reason != omit:
                frozen_fallback(history,first,last,sid,observer,points,
                                ny,nz,lx,ly,lz,hx,hy,hz,axis,clock,dt,available,invalid,values)
        elif lo < hi:
            accumulate_taps(history,sid,start,lo,hi,weights,tick,values)
            _reflect_tangents(values,u,v)
    partials = cuda.shared.array((3,THREADS),dtype=float64)
    for component in range(3):
        partials[component,lane] = values[component]
    if tally:
        misses = cuda.syncthreads_count(int32(reason==MISSING_KEY))
        unsafe = cuda.syncthreads_count(int32(reason==UNSAFE_TEMPLATE))
        unavailable = cuda.syncthreads_count(int32(reason==UNAVAILABLE_HISTORY))
        if lane==0:
            if misses:
                cuda.atomic.add(breakdown,0,misses)
            if unsafe:
                cuda.atomic.add(breakdown,1,unsafe)
            if unavailable:
                cuda.atomic.add(breakdown,2,unavailable)
    else:
        cuda.syncthreads()
    # Keep the P55EI FP64 pairings; this kernel is only used in diagnostic passes.
    stride = THREADS//2
    while stride:
        if lane < stride:
            for component in range(3):
                partials[component,lane] += partials[component,lane+stride]
        cuda.syncthreads()
        stride //= 2
    if lane==0:
        for component in range(3):
            value = partials[component,0]
            if value!=0.:
                cuda.atomic.add(output,(observer,component),value)


def _dispatch(operator,index,cache,points,lattice,tick,available,guard,*,
              mode,profile=False,folded=None):
    cp = operator.cp
    if (points.ndim!=2 or points.shape[1]!=3 or not len(points)
            or points.shape!=lattice.shape or points.dtype!=cp.float64 or lattice.dtype!=cp.int32):
        raise QualityError('Expected registered FP64 query coordinates and matching int32 lattice rows')
    if int(tick)!=tick or int(available)!=available or not 0<=available<=tick:
        raise QualityError('P55EJ query requires an integer fine clock and a causally available prefix')
    tick,available = int(tick),int(available)
    stream = cp.cuda.get_current_stream()
    if stream.ptr!=cp.cuda.Stream.null.ptr:
        raise QualityError('P55EJ must use the original default CUDA stream')
    internal = mode=='physical'
    tally,omit = (False,NO_REASON) if internal else DIAGNOSTIC_MODES[mode]
    timers = Timers(cp) if profile else None
    stage = timers.stage if timers is not None else lambda *_: nullcontext()
    clock = tick*operator.dt
    if not internal:
        stream.synchronize()
    started = perf_counter()
    with stage('setup'):
        output = cp.zeros((len(points),6),dtype=cp.float64)
        flags = cp.zeros((7,2),dtype=cp.int64)
        reasons = None if internal else cp.zeros((3,3),dtype=cp.int64)
        counts = np.zeros((4,2),dtype=np.int64)
        rho_scale = np.prod(operator.spacing)/(4*np.pi)
        face_scales = operator.spacing/(4*np.pi)
    for layout,(tiles,bounds,geom) in enumerate(operator.tables):
        if not len(tiles):
            continue
        axis = layout-1
        for offset in range(0,len(points),BATCH):
            with stage('guards',False):
                guard()
            batch = points[offset:offset+BATCH]
            n_pairs = len(batch)*len(tiles)
            with stage('screening'):
                mask = cp.empty(n_pairs,dtype=cp.bool_)
                work_mask[(n_pairs+255)//256,256](batch,bounds,clock,mask)
                picked = cp.flatnonzero(mask)
            counts[layout] += n_pairs,picked.size
            if not picked.size:
                continue
            with stage('setup'):
                values = cp.zeros((len(batch),3),dtype=cp.float64)
            source = (operator.history[layout],operator.first[layout],operator.last[layout],
                      tiles,picked,batch,*geom,axis,clock,operator.dt)
            target = output[offset:offset+len(batch)]
            if axis<0:
                with stage('rho'):
                    sum_tiles[picked.size,THREADS](*source,available,values,flags[layout])
                with stage('assemble'):
                    target[:,:3] += rho_scale*values
            else:
                face_args = (*source,tick,available,index.source_lattice[axis],lattice[offset:offset+BATCH],
                             index.key_map[axis],cache['offsets'],cache['first_shell'],cache['weights'],
                             cache['safe'],values,flags[layout],flags[axis+4,:1])
                with stage('face_j'):
                    if internal:
                        if folded is None:
                            sum_block_count[picked.size,THREADS](*face_args)
                        else:
                            sum_folded[picked.size,THREADS](*face_args,folded)
                    else:
                        sum_classified[picked.size,THREADS](*face_args[:-1],reasons[axis],tally,omit)
                with stage('assemble'):
                    scale = face_scales[axis]
                    target[:,axis] += scale*values[:,0]
                    target[:,3+(axis+1)%3] += scale*values[:,1]
                    target[:,3+(axis+2)%3] += scale*values[:,2]
    with stage('validation'):
        state = cp.asnumpy(flags)
        by_axis = cp.asnumpy(reasons) if tally else None
        if np.any(state[:4]):
            raise QualityError(f'Unavailable or singular {mode} G4 stencil at tick {tick}, prefix {available}: {state[:4].tolist()}')
    with stage('device_to_host'):
        answer = cp.asnumpy(output)
    with stage('validation',False):
        if not np.isfinite(answer).all():
            raise QualityError(f'Nonfinite {mode} result at fine tick {tick}')
    if internal:
        return answer,counts,state[4:,0].copy()
    with stage('host_to_device'):
        device_answer = cp.asarray(answer)
    with stage('final_sync',False):
        stream.synchronize()
    wall = perf_counter()-started
    return answer,dict(
        arm=mode,wall_s=wall,fine_tick=tick,available_fine_tick=available,instrumented=bool(profile),
        qualification=('FULL_FIELDS_AND_FALLBACK_REASON_COUNTS' if tally else
                       'FULL_FIELDS_NO_COUNTERS' if omit==NO_REASON else 'DIAGNOSTIC_PARTIAL_FACE_J_PLUS_ORIGINAL_RHO'),
        tile_counts=counts.tolist(),tile_count_layouts=('rho','Jx','Jy','Jz'),
        tile_count_columns=('candidate_point_tile_pairs','selected_point_tile_pairs'),
        fallback_pairs_Jx_Jy_Jz=by_axis.sum(axis=1).tolist() if tally else None,
        fallback_reasons_by_axis={key:{reason:int(value) for reason,value in zip(REASON_NAMES,row)}
                                  for key,row in zip(('Jx','Jy','Jz'),by_axis)} if tally else None,
        cuda_seconds=timers.cuda_seconds() if profile else None,
        host_enqueue_or_sync_seconds=timers.host if profile else None,
        transfer_bytes=dict(device_to_host=int(answer.nbytes),host_to_device=int(device_answer.nbytes),
                            validation_flags_device_to_host=int(state.nbytes+(by_axis.nbytes if tally else 0))),
        timing_scope=('Inclusion/exclusion passes share dispatch, causal checks, screening and rank reduction. '
                      'Face-J differences are marginal counterfactuals and cannot be summed.'))


def query(operator,index,cache,points,lattice,tick,available,guard,*,mode='full',profile=False):
    """Benchmark a complete BLOCK_COUNT query, or an explicitly diagnostic control."""
    if mode=='full':
        return run_query(operator,index,cache,points,lattice,tick,available,guard,
                         arm='BLOCK_COUNT',profile=profile)
    if mode not in DIAGNOSTIC_MODES:
        raise ValueError(f'Unknown P55EJ diagnostic mode: {mode}')
    return _dispatch(operator,index,cache,points,lattice,tick,available,guard,
                     mode=mode,profile=profile)


def physical_query(operator,index,cache,points,lattice,tick,available,guard,*,folded=None):
    """Keep the P55EH online host result contract without a diagnostic upload."""
    return _dispatch(operator,index,cache,points,lattice,tick,available,guard,
                     mode='physical',folded=folded)
