"""Cull provable zeros before calling the unchanged P55DZ face integrand."""

import math

import numpy as np
from numba import cuda, float64

from dz_face_integrals import THREADS, center_relative, rectangle, pair_value
from dz_query import native_shapes
from kit import QualityError


TILE = np.array([4,4,8],dtype=np.int64)
BATCH = 4096


def spatial_tiles(ids, shape, left, spacing, axis, first, last, dt):
    """Group actual global-addressed history columns in bounded native boxes."""
    coords = np.column_stack(np.unravel_index(ids,shape))
    groups = tuple((np.asarray(shape)+TILE-1)//TILE)
    index = np.ravel_multi_index((coords//TILE).T,groups)
    order = np.argsort(index,kind='stable')
    boundaries = np.r_[0,np.flatnonzero(np.diff(index[order]))+1,len(ids)]
    groups = len(boundaries)-1 if len(ids) else 0
    tiles = np.full((groups,THREADS),-1,dtype=np.int64)
    bounds = np.empty((groups,8),dtype=np.float64)
    centered = np.arange(3)!=axis
    half = .5*spacing*centered if axis>=0 else np.zeros(3)
    centers = left+(coords+.5*centered)*spacing
    for t in range(groups):
        active = order[boundaries[t]:boundaries[t+1]]
        nodes = ids[active]
        if len(nodes)>THREADS:
            raise ValueError('Native spatial tile has more than 128 columns')
        tiles[t,:len(nodes)] = nodes
        bounds[t,:3] = np.min(centers[active],axis=0)-half
        bounds[t,3:6] = np.max(centers[active],axis=0)+half
        # +/- 3 slots covers both interpolated tables and each derivative
        # predecessor, with room for roundoff at a knot.
        bounds[t,6] = max(int(np.min(first[nodes]))-3,0)*dt
        bounds[t,7] = (int(np.max(last[nodes]))+3)*dt
    np.testing.assert_array_equal(np.sort(tiles[tiles>=0]),ids)
    return tiles,bounds


@cuda.jit
def work_mask(points, bounds, time, mask):
    k = cuda.grid(1)
    if k>=mask.size:
        return
    a,b = k//bounds.shape[0], k%bounds.shape[0]
    upper = time-bounds[b,6]+1e-12
    lower = time-bounds[b,7]-1e-12
    accepted = False
    if upper>=0.:
        dmin2,dmax2 = 0.,0.
        for j in range(3):
            x = points[a,j]
            lo,hi = bounds[b,j],bounds[b,j+3]
            near = max(lo-x,x-hi,0.)
            far = max(abs(lo-x),abs(x-hi))
            dmin2 += near*near
            dmax2 += far*far
        accepted = dmin2<=upper*upper and (lower<=0. or dmax2>=lower*lower)
    mask[k] = accepted


@cuda.jit
def sum_tiles(history, first, last, tiles, pairs, points,
              ny, nz, lx, ly, lz, hx, hy, hz, axis, time, dt, available, output, invalid):
    g, lane = cuda.blockIdx.x,cuda.threadIdx.x
    pair = pairs[g]
    observer,tile = pair//tiles.shape[0],pair%tiles.shape[0]
    sid = tiles[tile,lane]
    values = cuda.local.array(3,dtype=float64)
    for k in range(3):
        values[k] = 0.
    if sid>=0:
        x,y,z = center_relative(sid,ny,nz,lx,ly,lz,hx,hy,hz,points,observer,axis)
        if axis<0:
            r = math.sqrt(x*x+y*y+z*z)
            q,dq = pair_value(history,sid,0,r,time,dt,available,invalid)
            if q!=0. or dq!=0.:
                m = (q/r+dq)/(r*r)
                values[0],values[1],values[2] = x*m,y*m,z*m
        elif axis==0:
            rectangle(history,sid,abs(x),y,z,hy,hz,time,dt,available,first[sid],last[sid],4,invalid,values)
        elif axis==1:
            rectangle(history,sid,abs(y),z,x,hz,hx,time,dt,available,first[sid],last[sid],4,invalid,values)
        else:
            rectangle(history,sid,abs(z),x,y,hx,hy,time,dt,available,first[sid],last[sid],4,invalid,values)
    block = cuda.shared.array((3,THREADS),dtype=float64)
    for i in range(3):
        block[i,lane] = values[i]
    cuda.syncthreads()
    stride = THREADS//2
    while stride:
        if lane<stride:
            for i in range(3):
                block[i,lane] += block[i,lane+stride]
        cuda.syncthreads()
        stride //= 2
    if lane==0:
        for i in range(3):
            if block[i,0]!=0.:
                cuda.atomic.add(output,(observer,i),block[i,0])


class TiledQuery:
    def __init__(self,cp,shape,left,spacing,history,first,last,ids,dt):
        if int(np.prod(TILE))!=THREADS:
            raise ValueError('Native tile dimensions do not match the fixed thread block')
        self.cp,self.history,self.first,self.last,self.spacing,self.dt = cp,history,first,last,spacing,dt
        self.tables = []
        for i,(native,active) in enumerate(zip(native_shapes(shape),ids)):
            tiles,bounds = spatial_tiles(active,native,left,spacing,i-1,
                                        cp.asnumpy(first[i]),cp.asnumpy(last[i]),dt)
            if not np.isfinite(bounds).all():
                raise QualityError('Nonfinite native tile bounds')
            self.tables.append((cp.asarray(tiles),cp.asarray(bounds),(*native[1:],*left,*spacing)))

    def evaluate(self,points,tick,available,guard):
        cp = self.cp
        t = tick*self.dt
        output = cp.zeros((len(points),6),dtype=cp.float64)
        invalid = cp.zeros((4,2),dtype=cp.int64)
        counts = np.zeros((4,2),dtype=np.int64)
        for i,(tiles,bounds,geom) in enumerate(self.tables):
            if not len(tiles):
                continue
            axis = i-1
            for first in range(0,len(points),BATCH):
                guard()
                batch = points[first:first+BATCH]
                pairs = len(batch)*len(tiles)
                mask = cp.empty(pairs,dtype=cp.bool_)
                work_mask[(pairs+255)//256,256](batch,bounds,t,mask)
                chosen = cp.flatnonzero(mask)
                counts[i,0] += pairs
                counts[i,1] += chosen.size
                if not chosen.size:
                    continue
                value = cp.zeros((len(batch),3),dtype=cp.float64)
                sum_tiles[chosen.size,THREADS](self.history[i],self.first[i],self.last[i],tiles,chosen,batch,
                                  *geom,axis,t,self.dt,available,value,invalid[i])
                target = output[first:first+len(batch)]
                if axis<0:
                    target[:,:3] += (np.prod(self.spacing)/(4*np.pi))*value
                else:
                    scale = self.spacing[axis]/(4*np.pi)
                    target[:,axis] += scale*value[:,0]
                    target[:,3+(axis+1)%3] += scale*value[:,1]
                    target[:,3+(axis+2)%3] += scale*value[:,2]
        bad = cp.asnumpy(invalid)
        if np.any(bad):
            raise QualityError(f'Unavailable stencil or singular geometry at tick {tick}: {bad.tolist()}')
        answer = cp.asnumpy(output)
        if not np.isfinite(answer).all():
            raise QualityError('Nonfinite output in unified native query')
        return answer,counts
