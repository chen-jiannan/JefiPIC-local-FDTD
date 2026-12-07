"""Evaluate only the electric values read by the frozen odd PEC boundary."""

import hashlib
import math

import numpy as np
from numba import cuda, float64, int32

from cache_eval import frozen_fallback
from dz_face_integrals import center_relative, pair_value
from ea_tiled_query import BATCH, THREADS, work_mask
from ej_dispatch import NO_REASON, classify
from kit import QualityError


class BoundaryDemand:
    """Recover electric sample demand from the actual Yee boundary gather."""

    def __init__(self, cp, extractor):
        self.cp = cp
        self.extractor = extractor
        n = int(extractor.count)
        if n <= 0 or len(extractor.boundary) != 3 or len(extractor.e_shapes) != 3:
            raise QualityError('Invalid original PEC electric boundary plan')
        required = np.zeros((n, 3), dtype=bool)
        self.field_counts, self.shared_counts = [], []
        sha = hashlib.sha256(np.asarray([n],dtype='<i8').tobytes())
        for component,plan in enumerate(extractor.boundary):
            first,second,indices,shared,counts = (cp.asnumpy(x) for x in
                    (plan.first_pair,plan.second_pair,plan.field_indices,plan.shared,plan.counts))
            size = len(indices)
            shape = tuple(extractor.e_shapes[component])
            if (indices.ndim!=1 or indices.dtype.kind not in 'ui'
                    or first.shape!=(size,2) or second.shape!=(size,2)
                    or first.dtype.kind not in 'ui' or second.dtype.kind not in 'ui'
                    or shared.shape!=(size,) or shared.dtype!=np.bool_ or counts.shape!=(size,)
                    or not np.array_equal(counts,np.where(shared,2.,1.))
                    or np.any(indices<0) or np.any(indices>=math.prod(shape))
                    or len(np.unique(indices))!=size
                    or np.any(first<0) or np.any(first>=n)
                    or np.any(second<0) or np.any(second>=n)):
                raise QualityError(f'Invalid frozen Yee gather for electric component {component}')
            required[first.ravel(),component] = True
            required[second[shared].ravel(),component] = True
            self.field_counts.append(size)
            self.shared_counts.append(int(np.count_nonzero(shared)))
            for x,dtype in ((shape,'<i8'),(indices,'<i8'),(first,'<i8'),(second,'<i8'),
                            (shared,'u1'),(counts,'<f8')):
                data = np.asarray(x,dtype=dtype)
                sha.update(np.asarray(data.shape,dtype='<i8').tobytes())
                sha.update(data.tobytes())
        if not required.any():
            raise QualityError('No electric values are read by the original boundary')
        self.sha256 = sha.hexdigest()
        self.required_E = required
        self.rho_rows = np.flatnonzero(required.any(axis=1))
        self.rows = (self.rho_rows,*(np.flatnonzero(required[:,component]) for component in range(3)))
        self._points = self._lattice = self._bound = None

    def bind(self, points, lattice):
        # Immutable wall positions and row IDs can be compacted once per run.
        if points is not self._points or lattice is not self._lattice:
            cp = self.cp
            bound = []
            for layout,host_rows in enumerate(self.rows):
                rows = cp.asarray(host_rows)
                mask = cp.asarray(self.required_E[host_rows]) if layout==0 else None
                bound.append((rows,points[rows],lattice[rows],mask))
            self._points,self._lattice,self._bound = points,lattice,tuple(bound)
        return self._bound

    def report(self):
        return dict(boundary_plan_sha256=self.sha256,observation_rows=len(self.required_E),
                    required_E_by_component=np.sum(self.required_E,axis=0).tolist(),
                    rho_observation_rows=len(self.rho_rows),Yee_targets_by_component=self.field_counts,
                    shared_Yee_targets_by_component=self.shared_counts,
                    reads='first_pair plus second_pair where shared; original apply_boundary arithmetic')

    def compare(self, candidate, reference):
        """Check demanded values and the actual field writes of the original boundary."""
        cp,n = self.cp,len(self.required_E)
        candidate,reference = np.asarray(candidate),np.asarray(reference)
        if (candidate.shape!=(n,6) or reference.shape!=(n,6)
                or candidate.dtype!=np.float64 or reference.dtype!=np.float64
                or not np.isfinite(candidate).all() or not np.isfinite(reference).all()):
            raise QualityError('Invalid wall field in demanded-electric comparison')
        atol,rtol = 1.e-10,2.e-6

        def errors(actual,expected):
            diff = np.abs(actual-expected)
            return (float(np.max(diff,initial=0.)),
                    float(np.max(diff/(atol+rtol*np.abs(expected)),initial=0.)))

        scratch = tuple(cp.empty(shape,dtype=cp.float64) for shape in self.extractor.e_shapes)
        targets,residuals = [],[]
        for arr in (reference,candidate):
            residual = self.extractor.apply_boundary(scratch,cp.asarray(arr))
            targets.append(tuple(cp.asnumpy(field.reshape(-1)[plan.field_indices])
                                 for field,plan in zip(scratch,self.extractor.boundary)))
            residuals.append(float(residual.item()))
        reads,actual_writes,shared_writes = [],[],[]
        for component,plan in enumerate(self.extractor.boundary):
            wanted = self.required_E[:,component]
            reads.append(errors(candidate[wanted,component],reference[wanted,component]))
            expected,actual = targets[0][component],targets[1][component]
            actual_writes.append(errors(actual,expected))
            shared = cp.asnumpy(plan.shared)
            shared_writes.append(errors(actual[shared],expected[shared]))
        discarded_zero = not (np.any(candidate[:,3:]) or np.any(candidate[:,:3][~self.required_E]))
        ratio = [x[1] for x in reads]
        writes_ratio = [x[1] for x in actual_writes]
        return dict(passed=bool(discarded_zero and max(ratio+writes_ratio)<=1. and all(r==0. for r in residuals)),
                    max_abs_by_component=[x[0] for x in reads], max_mixed_ratio_by_component=ratio,
                    boundary_target_max_abs_by_component=[x[0] for x in actual_writes],
                    boundary_target_max_mixed_ratio_by_component=writes_ratio,
                    shared_target_max_mixed_ratio_by_component=[x[1] for x in shared_writes],
                    boundary_plan_sha256=self.sha256, reference_boundary_residual=residuals[0],
                    candidate_boundary_residual=residuals[1], undemanded_values_zero=bool(discarded_zero),
                    atol=atol,rtol=rtol)


@cuda.jit(device=True,inline=True)
def _scalar_e(history,sid,start,lo,hi,weights,folded,tick):
    """Original folded sum restricted to the face current's electric term."""
    size = hi-lo
    row = tick-lo
    if size<3:
        older,middle,newest = history[row,sid],history[row+1,sid],history[row+2,sid]
        result = 0.
        for i in range(size):
            idx = start+i
            if older!=0. or middle!=0. or newest!=0.:
                result += (newest*weights[idx,0,0]+middle*weights[idx,1,0]+older*weights[idx,2,0])
            if i+1<size:
                newest,middle = middle,older
                row -= 1
                older = history[row,sid]
        return result
    end = start+size-1
    result = 0.
    current = history[row+2,sid]
    if current!=0.:
        result += current*weights[start,0,0]
    current = history[row+1,sid]
    if current!=0.:
        result += current*(weights[start,1,0]+weights[start+1,0,0])
    for i in range(size-2):
        current = history[row-i,sid]
        if current!=0.:
            result += current*folded[start+i,0]
    current = history[row-(size-2),sid]
    if current!=0.:
        result += current*(weights[end-1,2,0]+weights[end,1,0])
    current = history[row-(size-1),sid]
    if current!=0.:
        result += current*weights[end,2,0]
    return result


@cuda.jit
def sum_e_face(history,first,last,tiles,pairs,points,ny,nz,lx,ly,lz,hx,hy,hz,axis,clock,dt,tick,available,
               source_lattice,observer_lattice,key_map,offsets,first_shell,weights,safe,folded,
               output,invalid,fallback_pairs):
    pair,lane = pairs[cuda.blockIdx.x],cuda.threadIdx.x
    obs,tile = pair//tiles.shape[0],pair%tiles.shape[0]
    sid = tiles[tile,lane]
    fallback = False
    value = 0.
    if sid>=0 and first[sid]<=last[sid]:
        reason,start,lo,hi,_,_ = classify(history,first,last,sid,obs,axis,tick,available,source_lattice,
                                           observer_lattice,key_map,offsets,first_shell,safe)
        fallback = reason!=NO_REASON
        if fallback:
            terms = cuda.local.array(3,dtype=float64)
            terms[0],terms[1],terms[2] = 0.,0.,0.
            frozen_fallback(history,first,last,sid,obs,points,ny,nz,lx,ly,lz,hx,hy,hz,axis,
                            clock,dt,available,invalid,terms)
            value = terms[0]
        elif lo<hi:
            value = _scalar_e(history,sid,start,lo,hi,weights,folded,tick)
    partials = cuda.shared.array(THREADS,dtype=float64)
    partials[lane] = value
    active = cuda.syncthreads_count(int32(fallback))
    stride = THREADS//2
    while stride:
        if lane<stride:
            partials[lane] += partials[lane+stride]
        cuda.syncthreads()
        stride //= 2
    if lane==0:
        if active:
            cuda.atomic.add(fallback_pairs,0,active)
        if partials[0]!=0.:
            cuda.atomic.add(output,obs,partials[0])


@cuda.jit
def sum_e_rho(history,tiles,pairs,points,demand,ny,nz,lx,ly,lz,hx,hy,hz,clock,dt,available,output,invalid):
    pair,lane = pairs[cuda.blockIdx.x],cuda.threadIdx.x
    obs,tile = pair//tiles.shape[0],pair%tiles.shape[0]
    sid = tiles[tile,lane]
    partials = cuda.shared.array((3,THREADS),dtype=float64)
    for component in range(3):
        partials[component,lane] = 0.
    if sid>=0:
        x,y,z = center_relative(sid,ny,nz,lx,ly,lz,hx,hy,hz,points,obs,-1)
        r = math.sqrt(x*x+y*y+z*z)
        q,dq = pair_value(history,sid,0,r,clock,dt,available,invalid)
        if q!=0. or dq!=0.:
            m = (q/r+dq)/(r*r)
            if demand[obs,0]:
                partials[0,lane] = x*m
            if demand[obs,1]:
                partials[1,lane] = y*m
            if demand[obs,2]:
                partials[2,lane] = z*m
    cuda.syncthreads()
    stride = THREADS//2
    while stride:
        if lane<stride:
            for component in range(3):
                if demand[obs,component]:
                    partials[component,lane] += partials[component,lane+stride]
        cuda.syncthreads()
        stride //= 2
    if lane==0:
        for component in range(3):
            if partials[component,0]!=0.:
                cuda.atomic.add(output,(obs,component),partials[component,0])


def query_tangent(operator,index,cache,points,lattice,tick,available,guard,demand,*,folded=None):
    """Run the odd wall clock, returning zeros in unread columns for `apply_boundary`."""
    cp = operator.cp
    if (points.shape!=(len(demand.required_E),3) or lattice.shape!=points.shape
            or points.dtype!=cp.float64 or lattice.dtype!=cp.int32 or cp is not demand.cp
            or folded is None or folded.shape!=(cache['weights'].shape[0],3) or folded.dtype!=cp.float64):
        raise QualityError('Expected validated odd wall plan, original coordinates and folded FP64 weights')
    if int(tick)!=tick or tick<0 or tick%4!=2 or available!=tick:
        raise QualityError('Odd wall query cannot read past its committed fine step')
    tick,available = int(tick),int(available)
    stream = cp.cuda.get_current_stream()
    if stream.ptr!=cp.cuda.Stream.null.ptr:
        raise QualityError('Odd tangent query requires the original default stream')
    clock = tick*operator.dt
    output = cp.zeros((len(points),6),dtype=cp.float64)
    flags = cp.zeros((7,2),dtype=cp.int64)
    counts = np.zeros((4,2),dtype=np.int64)
    rho_scale = np.prod(operator.spacing)/(4*np.pi)
    j_scale = operator.spacing/(4*np.pi)
    queries = demand.bind(points,lattice)
    for layout,(tiles,bounds,geom) in enumerate(operator.tables):
        axis = layout-1
        rows,xyz,coords,component_mask = queries[layout]
        if not len(tiles) or not len(rows):
            continue
        for offset in range(0,len(rows),BATCH):
            guard()
            batch = xyz[offset:offset+BATCH]
            dst = rows[offset:offset+BATCH]
            n_pairs = len(batch)*len(tiles)
            mask = cp.empty(n_pairs,dtype=cp.bool_)
            work_mask[(n_pairs+255)//256,256](batch,bounds,clock,mask)
            picked = cp.flatnonzero(mask)
            counts[layout] += n_pairs,picked.size
            if not picked.size:
                continue
            if axis<0:
                value = cp.zeros((len(batch),3),dtype=cp.float64)
                sum_e_rho[picked.size,THREADS](operator.history[layout],tiles,picked,batch,
                                               component_mask[offset:offset+BATCH],*geom,clock,operator.dt,
                                               available,value,flags[layout])
                output[dst,:3] = rho_scale*value
            else:
                value = cp.zeros(len(batch),dtype=cp.float64)
                sum_e_face[picked.size,THREADS](operator.history[layout],operator.first[layout],operator.last[layout],
                                                tiles,picked,batch,*geom,axis,clock,operator.dt,tick,available,
                                                index.source_lattice[axis],coords[offset:offset+BATCH],index.key_map[axis],
                                                cache['offsets'],cache['first_shell'],cache['weights'],cache['safe'],
                                                folded,value,flags[layout],flags[axis+4,:1])
                output[dst,axis] += j_scale[axis]*value
    state = cp.asnumpy(flags)
    if np.any(state[:4]):
        raise QualityError(f'Invalid demanded-electric stencil at tick {tick}: {state[:4].tolist()}')
    answer = cp.asnumpy(output)
    if not np.isfinite(answer).all():
        raise QualityError(f'Nonfinite demanded-electric field at tick {tick}')
    return answer,counts,state[4:,0].copy()
