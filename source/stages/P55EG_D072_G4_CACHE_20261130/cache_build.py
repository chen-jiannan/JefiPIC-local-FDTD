"""Build FP64 G4 weights for repeated native rectangular-face displacements."""

import math
from time import perf_counter

import numpy as np
from numba import cuda

from dz_face_integrals import G4, W4
from kit import QualityError, ResourceError


THREADS = 128
RESERVE_BYTES = 8 * 2**30
SCRATCH_MARGIN_BYTES = 128 * 2**20
MAX_TABLE_BYTES = 6 * 2**30


@cuda.jit
def _envelopes(relative, h, dt, first, count, safe):
    key = cuda.grid(1)
    if key >= relative.shape[0]:
        return
    normal, u, v = relative[key,0], relative[key,1], relative[key,2]
    a, c = max(u-.5*h,0.), max(v-.5*h,0.)
    b, d = u+.5*h, v+.5*h
    near = math.sqrt(normal*normal+a*a+c*c)
    far = math.sqrt(normal*normal+b*b+d*d)
    lo, hi = int(math.floor(near/dt))+1, int(math.ceil(far/dt))
    safe[key] = near>1e-19 and hi>=lo and hi<=32767
    count[key] = hi-lo+1 if safe[key] else 0
    first[key] = lo if safe[key] else 0


@cuda.jit(device=True)
def _node(weights, base, low, high, normal, a, b, c, d, su, sv, bc, ad,
          left, right, z, weight, dt):
    """Apply the DZ angular factors to the exact J and derivative interpolation taps."""
    radius = left + (right-left)*(z*z*(3.-2.*z))
    jacobian = (right-left)*6.*z*(1.-z)*weight
    tangent2 = max(0., (radius-normal)*(radius+normal))
    if radius<=bc:
        u0, v0 = math.sqrt(max(0., tangent2-c*c)), c
    else:
        u0, v0 = b, math.sqrt(max(0., tangent2-b*b))
    if radius<=ad:
        u1, v1 = a, math.sqrt(max(0., tangent2-a*a))
    else:
        u1, v1 = math.sqrt(max(0., tangent2-d*d)), d
    cross = u0*v1-v0*u1
    if cross<=0.:
        return True
    delay = radius/dt
    shell = int(math.floor(delay))+1
    # The unmodified operator handles exceptional Gauss nodes at ambiguous
    # time knots. This also covers almost coincident geometry and time cuts.
    if abs(2.*delay-round(2.*delay))<=2e-10 or shell<low or shell>=high:
        return False
    value_row = int(math.floor(.5-delay))
    derivative_row = int(math.floor(1.-delay))
    if derivative_row != 1-shell or (value_row != -shell and value_row != 1-shell):
        return False
    value_fraction = (.5-delay)-value_row
    derivative_fraction = (1.-delay)-derivative_row
    row = base+shell-low
    angle = math.atan2(cross,u0*u1+v0*v1)
    electric = -jacobian*angle
    magnetic1 = -jacobian*sv*(u0-u1)
    magnetic2 = jacobian*su*(v1-v0)
    for tap in range(3):
        # History rows are, in this order, t-shell+2, t-shell+1, t-shell.
        if tap==0:
            derivative = derivative_fraction/dt
        elif tap==1:
            derivative = (1.-2.*derivative_fraction)/dt
        else:
            derivative = -(1.-derivative_fraction)/dt
        relative_row = 2-shell-tap
        sampled = 0.
        if relative_row==value_row:
            sampled = 1.-value_fraction
        elif relative_row==value_row+1:
            sampled = value_fraction
        magnetic = sampled/(radius*radius)+derivative/radius
        weights[row,tap,0] += electric*derivative
        weights[row,tap,1] += magnetic1*magnetic
        weights[row,tap,2] += magnetic2*magnetic
    return True


@cuda.jit(device=True)
def _interval(weights, base, low, high, normal, a, b, c, d, su, sv, bc, ad, left, right, dt):
    for i in range(2):
        node = G4[i]
        weight = .5*W4[i]
        if not _node(weights,base,low,high,normal,a,b,c,d,su,sv,bc,ad,
                     left,right,.5*(1.-node),weight,dt):
            return False
        if not _node(weights,base,low,high,normal,a,b,c,d,su,sv,bc,ad,
                     left,right,.5*(1.+node),weight,dt):
            return False
    return True


@cuda.jit(device=True)
def _segments(weights, base, low, high, normal, a, b, c, d, su, sv, bc, ad, left, right, dt):
    if right<=left:
        return True
    # At time n*dt every radius cut t-k*dt/2 belongs to this fixed half-step
    # lattice. The light cone r=t is itself one of the cuts.
    first_knot = int(math.floor(2.*left/dt))
    last_knot = int(math.ceil(2.*right/dt))
    for knot in range(first_knot,last_knot+1):
        cut = .5*knot*dt
        if left<cut<right:
            if not _interval(weights,base,low,high,normal,a,b,c,d,su,sv,bc,ad,left,cut,dt):
                return False
            left = cut
    return _interval(weights,base,low,high,normal,a,b,c,d,su,sv,bc,ad,left,right,dt)


@cuda.jit
def _construct(relative, h, dt, offsets, first, safe, weights):
    key = cuda.grid(1)
    if key >= relative.shape[0] or not safe[key]:
        return
    normal, u, v = relative[key,0], relative[key,1], relative[key,2]
    base = offsets[key]
    low = first[key]
    high = low+offsets[key+1]-base
    n2 = normal*normal
    for quadrant in range(4):
        su = 1. if quadrant<2 else -1.
        sv = 1. if quadrant%2==0 else -1.
        a,b = max(su*u-.5*h,0.), su*u+.5*h
        c,d = max(sv*v-.5*h,0.), sv*v+.5*h
        if b<=a or d<=c:
            continue
        start = math.sqrt(n2+a*a+c*c)
        end = math.sqrt(n2+b*b+d*d)
        bc = math.sqrt(n2+b*b+c*c)
        ad = math.sqrt(n2+a*a+d*d)
        mid1, mid2 = min(bc,ad), max(bc,ad)
        if not (_segments(weights,base,low,high,normal,a,b,c,d,su,sv,bc,ad,start,mid1,dt)
                and _segments(weights,base,low,high,normal,a,b,c,d,su,sv,bc,ad,mid1,mid2,dt)
                and _segments(weights,base,low,high,normal,a,b,c,d,su,sv,bc,ad,mid2,end,dt)):
            safe[key] = False
            return


def build_cache(cp, offsets_nv, face_spacing, dt, guard):
    """Return a shared delay-weight CSR table on the registered default stream.

    Each template is for the absolute displacement (normal, u, v) and a
    square native current patch of width face_spacing. A shell row k uses
    three source samples at integer rows [t-k+2, t-k+1, t-k] and is causal for
    t>=k. The cached magnetic factors are for nonnegative u and v.
    """
    start = perf_counter()
    relative = np.asarray(offsets_nv, dtype=np.float64)
    h, dt = float(face_spacing), float(dt)
    if (relative.ndim!=2 or relative.shape[1]!=3 or not len(relative)
            or not np.isfinite(relative).all() or np.any(relative<0.)
            or not math.isfinite(h) or h<=0. or not math.isfinite(dt) or dt<=0.):
        raise QualityError('Invalid static G4 displacements, face width or fine clock')
    guard()
    before = cp.cuda.runtime.memGetInfo()[0]
    device = cp.asarray(np.ascontiguousarray(relative))
    n = len(relative)
    first = cp.empty(n,dtype=cp.int16)
    count = cp.empty(n,dtype=cp.int32)
    safe = cp.empty(n,dtype=cp.bool_)
    launch = (n+THREADS-1)//THREADS, THREADS
    _envelopes[launch](device,h,dt,first,count,safe)
    offsets64 = cp.empty(n+1,dtype=cp.int64)
    offsets64[0] = 0
    cp.cumsum(count,dtype=cp.int64,out=offsets64[1:])
    rows = int(offsets64[-1].item())
    envelope_scan_wall_s = perf_counter()-start
    if rows > np.iinfo(np.int32).max:
        raise ResourceError(f'G4 cache has {rows} delay shells; exceeds FP64 table index capacity')
    table_bytes = rows*9*np.dtype(np.float64).itemsize + (n+1)*4 + n*3
    if table_bytes > MAX_TABLE_BYTES:
        raise ResourceError(f'G4 cache plan {table_bytes/2**30:.3f} GiB exceeds the 6 GiB table budget')
    guard()
    free = cp.cuda.runtime.memGetInfo()[0]
    if rows*72 + (n+1)*4 + RESERVE_BYTES + SCRATCH_MARGIN_BYTES > free:
        raise ResourceError(f'G4 cache requires {table_bytes/2**30:.3f} GiB plus the original 8 GiB reserve')
    started_weights = perf_counter()
    offsets = offsets64.astype(cp.int32)
    weights = cp.zeros((rows,3,3),dtype=cp.float64)
    _construct[launch](device,h,dt,offsets,first,safe,weights)
    cp.cuda.get_current_stream().synchronize()
    weights_build_wall_s = perf_counter()-started_weights
    populated = int(cp.count_nonzero(safe))
    guard()
    return dict(
        offsets=offsets, first_shell=first, weights=weights, safe=safe,
        stats=dict(template_count=n,cached_template_count=populated,fallback_template_count=n-populated,
                   shell_rows=rows,memory_bytes=table_bytes,planning_temporary_bytes=int(
                       device.nbytes+count.nbytes+offsets64.nbytes),
                   before_available_GiB=before/2**30,
                   after_available_GiB=cp.cuda.runtime.memGetInfo()[0]/2**30,
                   envelope_scan_wall_s=envelope_scan_wall_s,
                   weights_build_wall_s=weights_build_wall_s,build_wall_s=perf_counter()-start,
                   table_cap_GiB=MAX_TABLE_BYTES/2**30,
                   clock='Each integer radius shell k stores FP64 weights for J[t-k+2], J[t-k+1], J[t-k].'),
    )
