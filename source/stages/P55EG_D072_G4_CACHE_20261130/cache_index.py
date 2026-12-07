"""Exact aligned relative-displacement registration for native face caches."""

from math import prod

import numpy as np


DEFAULT_WORKSPACE_BYTES = 128 * 2**20


class CacheIndexUnavailable(ValueError):
    """The original geometry cannot be represented in the bounded aligned cache."""


def _lattice(points, origin, quantum, name):
    """Recover declared lattice indices, permitting coordinate-roundoff only."""
    a = np.asarray(points, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all():
        raise CacheIndexUnavailable(f'{name} must provide finite Cartesian coordinates')
    k = np.rint((a-origin)/quantum)
    if not np.isfinite(k).all() or np.max(np.abs(k)) >= np.iinfo(np.int32).max//4:
        raise CacheIndexUnavailable(f'{name} exceeds the cache integer range')
    displacement = k*quantum
    recovered = origin + displacement
    scale = np.maximum(np.maximum(np.abs(a), np.abs(origin)), np.abs(displacement))
    # Permit only evaluation-order roundoff of the same declared lattice.
    # The second bound also rejects lattices too small for their absolute origin.
    allowed = np.minimum(8*np.finfo(np.float64).eps*np.maximum(scale, quantum), 1e-12*quantum)
    error = np.abs(a-recovered)
    outside = error > allowed
    if outside.any():
        row, axis = np.unravel_index(outside.argmax(), outside.shape)
        raise CacheIndexUnavailable(
            f'{name} row {row}, axis {axis} does not match the common lattice '
            f'(error {error[row,axis]:.6g}, roundoff bound {allowed[row,axis]:.6g})'
        )
    return np.ascontiguousarray(k, dtype=np.int32), float(error.max())


def _slice(axis, begin, end):
    sl = [slice(None)]*3
    sl[axis] = slice(begin,end)
    return tuple(sl)


def _operand(shape, left, spacing, axis):
    centered = (np.arange(3) != axis) if axis >= 0 else np.ones(3)
    n = np.asarray(shape) + (np.arange(3) == axis)
    ijk = np.indices(tuple(n)).reshape(3,-1).T
    return left + (ijk + .5*centered)*spacing


def _magnitude(values, axis, lo):
    """Fold positive and negative offsets into a single nonnegative axis."""
    hi = lo + values.shape[axis] - 1
    shape = list(values.shape)
    shape[axis] = max(abs(lo),abs(hi)) + 1
    result = np.zeros(tuple(shape), dtype=bool)
    if hi >= 0:
        low = max(0,lo)
        result[_slice(axis,low,hi+1)] = values[_slice(axis,low-lo,hi-lo+1)]
    if lo < 0:
        high = min(-1,hi)
        samples = values[_slice(axis,0,high-lo+1)]
        result[_slice(axis,-high,-lo+1)] |= np.flip(samples,axis=axis)
    return result


def _required_offsets(observers, sources, budget, registered):
    """Form the exact difference occupancy without constructing any pair list."""
    axes = [np.unique(sources[:,axis]).astype(np.int64) for axis in range(3)]
    if prod(map(len,axes)) != len(sources):
        raise CacheIndexUnavailable('Native face coordinate keys are not a complete Cartesian lattice')
    lows = observers.min(axis=0).astype(np.int64)
    highs = observers.max(axis=0).astype(np.int64)
    dims = tuple(int(x) for x in highs-lows+1)
    if prod(dims)+registered > budget:
        raise CacheIndexUnavailable('Observer coordinate occupancy exceeds bounded index workspace')
    active = np.zeros(dims, dtype=bool)
    active[tuple((observers-lows).T)] = True
    # Native sources form a Cartesian product. Three independent unions of
    # shifted occupancy enumerate all signed observer-minus-source keys.
    for a,s in enumerate(axes):
        new_shape = list(active.shape)
        new_shape[a] += int(s[-1]-s[0])
        if active.nbytes+prod(new_shape)+registered > budget:
            raise CacheIndexUnavailable('Signed coordinate occupancy exceeds bounded index workspace')
        shifted = np.zeros(tuple(new_shape), dtype=bool)
        for v in s:
            begin = int(s[-1]-v)
            shifted[_slice(a,begin,begin+active.shape[a])] |= active
        del active
        lo = int(lows[a]-s[-1])
        hi = lo+shifted.shape[a]-1
        folded_shape = list(shifted.shape)
        folded_shape[a] = max(abs(lo),abs(hi))+1
        if shifted.nbytes+prod(folded_shape)+registered > budget:
            raise CacheIndexUnavailable('Folded coordinate occupancy exceeds bounded index workspace')
        active = _magnitude(shifted,a,lo)
        del shifted
    return active


class LatticeIndex:
    """Bind original aligned coordinates and share relative keys across J axes.

    The declared common length step allows recovery of integer coordinates.
    Incompatible points raise CacheIndexUnavailable for an uncached query.
    Isotropic native spacing lets the evaluator rotate to (normal, u, v)
    and restore the two tangent signs without changing the source layout.
    """

    def __init__(self, cp, source_grid, wall_points_np, cic_global_ids_np, quantum,
                 workspace_bytes=DEFAULT_WORKSPACE_BYTES):
        shape = tuple(source_grid['shape'])
        left = np.asarray(source_grid['left_boundary'],dtype=np.float64)
        h = np.asarray(source_grid['spacing'],dtype=np.float64)
        if (len(shape) != 3 or any(int(n) != n or n <= 0 for n in shape)
                or left.shape != (3,) or h.shape != (3,)
                or not np.isfinite(left).all() or not np.isfinite(h).all()
                or not np.all(h == h[0]) or h[0] <= 0.):
            raise CacheIndexUnavailable('Cache requires a finite isotropic native Cartesian source grid')
        if not np.isfinite(quantum) or quantum <= 0.:
            raise CacheIndexUnavailable('The declared common lattice step must be positive and finite')
        if not isinstance(workspace_bytes,int) or workspace_bytes <= 0:
            raise CacheIndexUnavailable('Expected a positive host workspace budget in bytes')
        shape = tuple(map(int,shape))
        steps = h/quantum
        if not np.isfinite(steps).all() or np.max(np.abs(steps-np.rint(steps))) > 8*np.finfo(float).eps*steps[0]:
            raise CacheIndexUnavailable('Source spacing is incommensurate with the declared common lattice')
        cic_ids = np.asarray(cic_global_ids_np)
        if (cic_ids.ndim != 1 or not cic_ids.size or cic_ids.dtype.kind not in 'iu'
                or not np.all((cic_ids >= 0) & (cic_ids < prod(shape)))):
            raise CacheIndexUnavailable('Expected original global CIC observation indices')
        wall_input = np.asarray(wall_points_np)
        if wall_input.ndim != 2 or wall_input.shape[1] != 3 or not len(wall_input):
            raise CacheIndexUnavailable('Wall must provide finite Cartesian coordinates')
        coordinate_rows = sum(prod(tuple(n+int(k==axis) for k,n in enumerate(shape)))
                              for axis in (-1,0,1,2))
        # Bound the transient reconstruction, sorting and registration arrays
        # before any coordinate or occupancy arrays are created.
        if (coordinate_rows+len(wall_input)+len(cic_ids))*256 > workspace_bytes:
            raise CacheIndexUnavailable('Coordinate registration exceeds bounded index workspace')
        cic_ids = np.unique(cic_ids.astype(np.int64))
        wall, wall_error = _lattice(wall_input,left,quantum,'Wall')
        cic, cic_error = _lattice(_operand(shape,left,h,-1),left,quantum,'CIC')
        combined = np.unique(np.concatenate((wall,cic[cic_ids]),axis=0),axis=0)
        sources = tuple(_lattice(_operand(shape,left,h,a),left,quantum,f'Native J axis {a}')
                        for a in range(3))
        source_lattice = tuple(pair[0] for pair in sources)
        registered = wall.nbytes+cic.nbytes+combined.nbytes+sum(x.nbytes for x in source_lattice)
        occupancy = None
        counts = []
        for a,src in enumerate(source_lattice):
            order = (a,(a+1)%3,(a+2)%3)
            required = _required_offsets(combined[:,order],src[:,order],workspace_bytes,
                                         registered+(occupancy.nbytes if occupancy is not None else 0))
            counts.append(int(np.count_nonzero(required)))
            if occupancy is None:
                occupancy = required
                del required
                continue
            large_shape = tuple(max(a,b) for a,b in zip(occupancy.shape,required.shape))
            if occupancy.nbytes+required.nbytes+prod(large_shape)+registered > workspace_bytes:
                raise CacheIndexUnavailable('Shared coordinate occupancy exceeds bounded index workspace')
            enlarged = np.zeros(large_shape,dtype=bool)
            enlarged[tuple(slice(n) for n in occupancy.shape)] |= occupancy
            enlarged[tuple(slice(n) for n in required.shape)] |= required
            occupancy = enlarged
            del required, enlarged
        nkeys = int(np.count_nonzero(occupancy))
        # NumPy can temporarily carry two int64 index tables while materializing
        # the key coordinates. Budget for both and the FP64 template offsets.
        final_bytes = occupancy.size*5+nkeys*72+registered
        if nkeys == 0 or nkeys >= np.iinfo(np.int32).max or final_bytes > workspace_bytes:
            raise CacheIndexUnavailable(f'Shared relative index needs {final_bytes} bytes of bounded host workspace')
        keys = np.argwhere(occupancy)
        offsets = np.ascontiguousarray(keys.astype(np.float64)*quantum)
        key_map = np.full(occupancy.shape,-1,dtype=np.int32)
        key_map[occupancy] = np.arange(nkeys,dtype=np.int32)
        del keys, occupancy
        tangent = np.maximum(offsets[:,1:]-.5*h[0],0.)
        clearance = np.sqrt(offsets[:,0]**2 + np.sum(tangent*tangent,axis=1))
        if not np.isfinite(clearance).all() or float(clearance.min()) <= 1e-19:
            raise CacheIndexUnavailable('An observation lies on a singular native current patch')
        self.source_lattice = tuple(cp.asarray(a) for a in source_lattice)
        self.wall_lattice = cp.asarray(wall)
        self.cic_lattice = cp.asarray(cic)
        shared = cp.asarray(key_map)
        self.key_map = (shared,)*3
        self.offsets_nv = offsets
        self.statistics = dict(
            status='ALIGNED_INDEX_READY',
            registered_lattice_quantum=float(quantum),
            integer_origin=left.tolist(),
            original_wall_rows=len(wall),
            registered_CIC_union_count=len(cic_ids),
            unique_observer_coordinates=len(combined),
            native_source_columns=[len(a) for a in source_lattice],
            full_wall_and_CIC_pair_count=int((len(wall)+len(cic_ids))*sum(len(a) for a in source_lattice)),
            relative_templates_per_orientation=counts,
            shared_relative_templates=nkeys,
            dense_index_shape=list(key_map.shape),
            shared_dense_index_bytes=key_map.nbytes,
            all_index_device_array_bytes=key_map.nbytes+wall.nbytes+cic.nbytes+sum(a.nbytes for a in source_lattice),
            offset_table_host_bytes=offsets.nbytes,
            host_index_workspace_budget_bytes=workspace_bytes,
            final_materialization_workspace_bound_bytes=final_bytes,
            min_observer_to_native_patch=float(clearance.min()),
            coordinate_roundoff_max=dict(wall=wall_error,CIC=cic_error,J=[pair[1] for pair in sources]),
        )
