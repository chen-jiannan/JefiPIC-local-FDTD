"""Evaluate the same current operator on any native orientation and point set."""

import numpy as np

from dz_face_integrals import THREADS, sum_face, sum_rho
from kit import QualityError


def view_nodes(nodes, shape, permutation):
    """Rotate the lattice index and retain the original native history column."""
    if permutation==(0,1,2):
        return nodes, nodes
    ijk = np.unravel_index(nodes, shape)
    rotated = np.ravel_multi_index(tuple(ijk[i] for i in permutation), tuple(shape[i] for i in permutation))
    order = np.argsort(rotated)
    return rotated[order], nodes[order]


def native_shapes(shape):
    return [tuple(n+int(axis==k) for k,n in enumerate(shape)) for axis in (-1,0,1,2)]


def coverage(points, support, shape, left, spacing, dt):
    """Exact minima on the union of all populated native cells and face patches."""
    stats = []
    for axis, active, native in zip((-1,0,1,2), support, native_shapes(shape)):
        if not active.size:
            stats.append({'axis':axis,'populated_columns':0,'minimum_distance':None})
            continue
        ijk = np.column_stack(np.unravel_index(active,native))
        centered = np.arange(3)!=axis
        centers = left + (ijk+.5*centered)*spacing
        half_width = spacing*.5*centered if axis>=0 else np.zeros(3)
        gap = min(float(np.linalg.norm(np.maximum(np.abs(centers-p)-half_width,0.),axis=1).min())
                  for p in points)
        # Separate node/derivative time tables need up to one extra committed row.
        lo = (.5 if axis<0 else 1.)*dt
        if gap<=lo+1e-12:
            raise QualityError(f'Populated native layout {axis} may need a future row or a singular patch: d={gap}')
        stats.append({'axis':axis,'populated_columns':int(active.size),'minimum_distance':gap,
                      'native_tangential_half_width':half_width})
    return stats


class Query:
    def __init__(self, cp, shape, left, spacing, history, first, last, support, dt):
        self.cp, self.dt = cp, dt
        self.shape, self.left, self.spacing = shape, np.asarray(left), np.asarray(spacing)
        self.history, self.first, self.last, self.support = history, first, last, support
        self.views = {}

    def view(self, permutation):
        if permutation not in self.views:
            cp = self.cp
            p = list(permutation)
            arrays = []
            for axis, ids, shape in zip((-1,0,1,2),self.support,native_shapes(self.shape)):
                native, slots = view_nodes(ids,shape,permutation)
                normal = permutation.index(axis) if axis>=0 else -1
                dims = tuple(shape[i] for i in p)
                geom = (*dims[1:], *self.left[p], *self.spacing[p])
                arrays.append((cp.asarray(native),cp.asarray(slots),geom,normal))
            self.views[permutation] = arrays
        return self.views[permutation]

    def evaluate(self, points, tick, available, order=4, rotation=(0,1,2)):
        if order not in (0,4,8) or rotation not in ((0,1,2),(1,2,0),(2,0,1)):
            raise ValueError('Unsupported quadrature order or noncyclic coordinate permutation')
        cp = self.cp
        points = cp.asarray(np.ascontiguousarray(points[:,list(rotation)]))
        fields = cp.zeros((4,len(points),3),dtype=cp.float64)
        invalid = cp.zeros((4,2),dtype=cp.int64)
        t = tick*self.dt
        for i,(native,slots,geom,axis) in enumerate(self.view(rotation)):
            if not native.size:
                continue
            if axis<0:
                blocks = (native.size*len(points)+THREADS-1)//THREADS
                sum_rho[blocks,THREADS](self.history[i],native,slots,points,*geom,t,self.dt,available,
                                      fields[i],invalid[i])
            else:
                blocks = ((native.size+THREADS-1)//THREADS)*len(points)
                sum_face[blocks,THREADS](self.history[i],self.first[i],self.last[i],native,slots,points,
                    *geom,axis,t,self.dt,available,order,fields[i],invalid[i])
        bad = cp.asnumpy(invalid)
        if np.any(bad):
            raise QualityError(f'Unavailable source stencil or singular face at tick {tick}: {bad.tolist()}')
        terms = cp.asnumpy(fields)
        vector = np.zeros((len(points),6),dtype=np.float64)
        coefficient = np.prod(self.spacing)/(4*np.pi)
        vector[:,:3] = coefficient*terms[0]
        for i in range(1,4):
            axis = rotation.index(i-1)
            # Face integration divides by physical face area, keeping the
            # original volume-weighted midpoint normalization in the limit.
            scale = self.spacing[i-1]/(4*np.pi) if order else coefficient
            vector[:,axis] += scale*terms[i,:,0]
            vector[:,3+(axis+1)%3] += scale*terms[i,:,1]
            vector[:,3+(axis+2)%3] += scale*terms[i,:,2]
        if not np.isfinite(vector).all():
            raise QualityError('Nonfinite unified direct field')
        return vector
