"""Rebuild G4 templates with lattice-certified coincident radial endpoints."""

import math
from time import perf_counter

import numpy as np

from cache_build import MAX_TABLE_BYTES, RESERVE_BYTES, SCRATCH_MARGIN_BYTES
from dz_face_integrals import G4, W4
from kit import QualityError, ResourceError


class UnresolvedTemplate(ValueError):
    """An existing unsafe template lacks a preserved-shell certificate."""


def _canonical_radius(squared, original, dt, ties):
    """Snap only mathematically identical endpoints, with a rounding bound."""
    # In D072 r_geom/q = sqrt(S) and r_clock/q = k/(4 sqrt(3)).
    squared_k = 48*squared
    k = math.isqrt(squared_k)
    if k*k != squared_k:
        return original
    cut = .5*k*dt
    shift = abs(cut-original)
    # Nonnegative products/sums, sqrt, and unit conversion in the original
    # path incur only a few FP64 roundings. A larger mismatch stays unsafe.
    ulp = max(math.ulp(cut),math.ulp(original))
    if shift > 8.*ulp:
        raise UnresolvedTemplate('EXACT_COINCIDENCE_EXCEEDS_FP64_ROUNDING_BOUND')
    ties.append((k,shift,shift/ulp))
    return cut


def _add_node(weights, low, normal, a, b, c, d, su, sv, bc, ad, left, right, z, weight, dt):
    """Use the original G4 angular factors and guarded natural-clock taps."""
    radius = left+(right-left)*(z*z*(3.-2.*z))
    jacobian = (right-left)*6.*z*(1.-z)*weight
    tangent2 = max(0.,(radius-normal)*(radius+normal))
    if radius <= bc:
        u0,v0 = math.sqrt(max(0.,tangent2-c*c)),c
    else:
        u0,v0 = b,math.sqrt(max(0.,tangent2-b*b))
    if radius <= ad:
        u1,v1 = a,math.sqrt(max(0.,tangent2-a*a))
    else:
        u1,v1 = math.sqrt(max(0.,tangent2-d*d)),d
    cross = u0*v1-v0*u1
    if cross <= 0.:
        return

    delay = radius/dt
    shell = math.floor(delay)+1
    if abs(2.*delay-round(2.*delay)) <= 2e-10:
        raise UnresolvedTemplate('NONEMPTY_PANEL_STILL_HAS_AMBIGUOUS_G4_NODE')
    if not 0 <= shell-low < len(weights):
        raise UnresolvedTemplate('NODE_OUTSIDE_ORIGINAL_RADIAL_SHELL_ENVELOPE')
    value_row = math.floor(.5-delay)
    derivative_row = math.floor(1.-delay)
    if derivative_row != 1-shell or value_row not in (-shell,1-shell):
        raise UnresolvedTemplate('NODE_OUTSIDE_ORIGINAL_THREE_ROW_STENCIL')
    value_fraction = .5-delay-value_row
    derivative_fraction = 1.-delay-derivative_row
    angle = math.atan2(cross,u0*u1+v0*v1)
    electric = -jacobian*angle
    magnetic1 = -jacobian*sv*(u0-u1)
    magnetic2 = jacobian*su*(v1-v0)
    for tap,derivative in enumerate((derivative_fraction/dt,(1.-2.*derivative_fraction)/dt,
                                     -(1.-derivative_fraction)/dt)):
        relative_row = 2-shell-tap
        sampled = 0.
        if relative_row==value_row:
            sampled = 1.-value_fraction
        elif relative_row==value_row+1:
            sampled = value_fraction
        magnetic = sampled/(radius*radius)+derivative/radius
        entry = weights[shell-low,tap]
        entry[0] += electric*derivative
        entry[1] += magnetic1*magnetic
        entry[2] += magnetic2*magnetic


def _segments(weights, low, geom, begin, end, dt):
    left2,left = begin
    right2,right = end
    if right2 == left2:
        # These angular endpoints have identical integer squared radii.
        if abs(right-left) > 8.*max(math.ulp(left),math.ulp(right)):
            raise UnresolvedTemplate('IDENTICAL_ANGULAR_RADII_EXCEED_FP64_ROUNDING_BOUND')
        return
    if right2 < left2 or right <= left:
        raise UnresolvedTemplate('STRICT_LATTICE_RADIAL_ORDER_NOT_REPRESENTABLE')
    # Strict integer inequalities admit only temporal boundaries inside the
    # angular interval. A duplicate boundary creates no extra FP64 panel.
    first = math.isqrt(48*left2)+1
    last = math.isqrt(48*right2-1)
    cuts = [.5*k*dt for k in range(first,last+1)]
    cuts.append(right)
    for cut in cuts:
        if cut <= left or cut > right:
            raise UnresolvedTemplate('STRICT_HALF_TICK_ORDER_NOT_REPRESENTABLE')
        for node,weight in zip(G4,W4):
            _add_node(weights,low,*geom,left,cut,.5*(1.-node),.5*weight,dt)
            _add_node(weights,low,*geom,left,cut,.5*(1.+node),.5*weight,dt)
        left = cut


def stable_template(relative, lattice, h, dt, low, count):
    """Return a certified replacement for one unsafe template's original shell rows."""
    if low <= 0 or count <= 0:
        raise UnresolvedTemplate('NO_ORIGINAL_RADIAL_SHELL_ENVELOPE')
    normal,u,v = map(float,relative)
    ni,ui,vi = map(int,lattice)
    n2,ni2 = normal*normal,ni*ni
    weights = np.zeros((count,3,3),dtype=np.float64)
    ties = []
    for su,sv in ((1,1),(1,-1),(-1,1),(-1,-1)):
        ai,bi = max(su*ui-3,0),su*ui+3
        ci,di = max(sv*vi-3,0),sv*vi+3
        if bi <= ai or di <= ci:
            continue
        a,b = max(su*u-.5*h,0.),su*u+.5*h
        c,d = max(sv*v-.5*h,0.),sv*v+.5*h
        if b <= a or d <= c:
            raise UnresolvedTemplate('STRICT_LATTICE_TANGENT_ORDER_NOT_REPRESENTABLE')
        # Reproduce the original FP64 geometry away from certified ties.
        endpoints = []
        for ai0,ci0,a0,c0 in ((ai,ci,a,c),(bi,ci,b,c),(ai,di,a,d),(bi,di,b,d)):
            squared = ni2+ai0*ai0+ci0*ci0
            radius = math.sqrt(n2+a0*a0+c0*c0)
            endpoints.append((squared,_canonical_radius(squared,radius,dt,ties)))
        start,bc,ad,end = endpoints
        lower,upper = sorted((bc,ad))
        geom = (normal,a,b,c,d,su,sv,bc[1],ad[1])
        for begin,stop in ((start,lower),(lower,upper),(upper,end)):
            _segments(weights,low,geom,begin,stop,dt)
    if not ties:
        raise UnresolvedTemplate('NO_EXACT_GEOMETRY_HALF_TICK_COINCIDENCE')
    if not np.isfinite(weights).all() or not np.any(weights):
        raise UnresolvedTemplate('INVALID_REBUILT_WEIGHT_TABLE')
    return weights,ties


def build_stable_cache(cp, index, base_cache, h, dt, guard):
    """Extend the immutable original G4 table only for certified unsafe keys."""
    started = perf_counter()
    guard()
    cp.cuda.Stream.null.synchronize()
    before = int(cp.cuda.runtime.memGetInfo()[0])
    quantum = float(index.statistics['registered_lattice_quantum'])
    relative = np.asarray(index.offsets_nv,dtype=np.float64)
    unsafe = np.flatnonzero(~cp.asnumpy(base_cache['safe']))
    stats = dict(original_unsafe_template_count=len(unsafe),patched_template_count=0,
                 device_free_before_bytes=before,device_free_after_bytes=before,additional_device_bytes=0,
                 recovered_keys=[], remaining_keys=[], exact_relation='Geometry/clock tie iff k^2=48*S',
                 changed_safe_templates=0, reused_offsets_and_first_shell=True)

    def unchanged(status):
        stats.update(status=status, remaining_unsafe_template_count=len(unsafe),
                     remaining_keys=unsafe.tolist(),build_wall_s=perf_counter()-started)
        return base_cache,stats

    if not (math.isfinite(quantum) and quantum>0. and h==6.*quantum and dt==quantum/(2.*math.sqrt(3.))):
        return unchanged('CLOCK_LAYOUT_NOT_CERTIFIED')
    if not len(unsafe):
        return unchanged('NO_UNSAFE_TEMPLATES')

    offsets = cp.asnumpy(base_cache['offsets'])
    first = cp.asnumpy(base_cache['first_shell'])
    if (relative.shape!=(base_cache['safe'].size,3) or len(first)!=len(relative)
            or len(offsets)!=len(relative)+1 or offsets[-1]!=len(base_cache['weights'])):
        raise QualityError('Inconsistent original cache registration')

    plan_rows,plan_weights,accepted = [],[],[]
    reasons = {}
    for key in unsafe.tolist():
        coords = relative[key]
        ids = np.rint(coords/quantum).astype(np.int64)
        if not np.array_equal(ids*quantum,coords):
            reasons[key] = 'DISPLACEMENT_NOT_EXACT_REGISTERED_LATTICE_REPRESENTATION'
            continue
        begin,end = int(offsets[key]),int(offsets[key+1])
        try:
            values,ties = stable_template(coords,ids,h,dt,int(first[key]),end-begin)
        except UnresolvedTemplate as exc:
            reasons[key] = str(exc)
            continue
        plan_rows.extend(range(begin,end))
        plan_weights.append(values)
        accepted.append(dict(key=key,offset_lattice=ids.tolist(),coincident_half_ticks=sorted({x[0] for x in ties}),
                             max_endpoint_shift=max(x[1] for x in ties),max_endpoint_shift_ulps=max(x[2] for x in ties)))
    stats['unresolved_reasons_by_key'] = reasons
    if not accepted:
        return unchanged('NO_UNSAFE_TEMPLATES_RECOVERED')
    stats['host_plan_wall_s'] = perf_counter()-started

    added = int(base_cache['weights'].nbytes+base_cache['safe'].nbytes)
    base_bytes = int(base_cache['stats']['memory_bytes'])
    if base_bytes+added > MAX_TABLE_BYTES:
        raise ResourceError('Simultaneous original and repaired G4 tables exceed the original cache budget')
    if added+RESERVE_BYTES+SCRATCH_MARGIN_BYTES > int(cp.cuda.runtime.memGetInfo()[0]):
        raise ResourceError('Insufficient free GPU memory for both tables plus the original reserve')
    keys = [row['key'] for row in accepted]
    copy_started = perf_counter()
    weights = base_cache['weights'].copy()
    safe = base_cache['safe'].copy()
    weights[cp.asarray(plan_rows,dtype=cp.int32)] = cp.asarray(np.concatenate(plan_weights,axis=0))
    safe[cp.asarray(keys,dtype=cp.int32)] = True
    cp.cuda.Stream.null.synchronize()
    guard()
    after = int(cp.cuda.runtime.memGetInfo()[0])
    remaining = list(reasons)
    stats.update(status='TARGETED_STABLE_CACHE_READY', patched_template_count=len(keys),
                 remaining_unsafe_template_count=len(remaining),recovered_keys=keys,remaining_keys=remaining,
                 recovered_endpoints=accepted,total_patch_rows=len(plan_rows),additional_device_bytes=added,
                 device_free_after_bytes=after,device_copy_and_apply_s=perf_counter()-copy_started,
                 build_wall_s=perf_counter()-started)
    repaired_stats = dict(base_cache['stats'],fallback_template_count=len(remaining),
                          cached_template_count=len(relative)-len(remaining))
    return dict(base_cache, weights=weights, safe=safe, stats=repaired_stats),stats
