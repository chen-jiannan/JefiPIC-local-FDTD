"""Retarded integration of constant tangential face patches on a native Yee grid."""

import math

from numba import cuda, float64

from half_clock_device import pair_value


THREADS = 128
G4 = (.3399810435848562648, .8611363115940525752)
W4 = (.6521451548625461426, .3478548451374538574)
G8 = (.1834346424956498049, .5255324099163289858, .7966664774136267396, .9602898564975362317)
W8 = (.3626837833783619829, .3137066458778872873, .2223810344533744705, .1012285362903762592)


@cuda.jit(device=True, inline=True)
def center_relative(node, ny, nz, lx, ly, lz, hx, hy, hz, points, observer, axis):
    ix, iy, iz = node//(ny*nz), (node//nz)%ny, node%nz
    x = points[observer,0] - (lx + (ix + (0. if axis==0 else .5))*hx)
    y = points[observer,1] - (ly + (iy + (0. if axis==1 else .5))*hy)
    z = points[observer,2] - (lz + (iz + (0. if axis==2 else .5))*hz)
    return x, y, z


@cuda.jit(device=True, inline=True)
def has_history(first, last, near, far, time, dt):
    # Covers both natural-clock J stencils including the derivative predecessor.
    # A strict margin avoids any sensitivity to a floating-point knot decision.
    return ((time-near)/dt + 3. >= first and (time-far)/dt - 3. <= last)


@cuda.jit(device=True)
def radial_node(history, sid, normal, a, b, c, d, sign_u, sign_v,
                corner_bc, corner_ad, left, right, z, weight, time, dt, available, invalid, terms):
    # Map quadratically near both ends to smooth the angular square-root cusps.
    # z is a Gauss node on [0,1].
    radius = left + (right-left)*(z*z*(3.-2.*z))
    jacobian = (right-left)*6.*z*(1.-z)*weight
    j, dj = pair_value(history,sid,3,radius,time,dt,available,invalid)
    if j==0. and dj==0.:
        return
    tangential2 = max(0., (radius-normal)*(radius+normal))
    # One allowed arc in the positive quadrant. The endpoints are the
    # intersection with either a constant-u edge or a constant-v edge.
    if radius<=corner_bc:
        u0, v0 = math.sqrt(max(0.,tangential2-c*c)), c
    else:
        u0, v0 = b, math.sqrt(max(0.,tangential2-b*b))
    if radius<=corner_ad:
        u1, v1 = a, math.sqrt(max(0.,tangential2-a*a))
    else:
        u1, v1 = math.sqrt(max(0.,tangential2-d*d)), d
    cross = u0*v1-v0*u1
    if cross<=0.:
        return
    angle = math.atan2(cross,u0*u1+v0*v1)
    # dA = r dr dtheta. Integrate the angular factors exactly.
    # Integral of u dtheta = sign_u*(v1-v0), of v dtheta = sign_v*(u0-u1).
    mag = jacobian*(j/(radius*radius)+dj/radius)
    terms[0] -= jacobian*dj*angle
    terms[1] -= mag*sign_v*(u0-u1)
    terms[2] += mag*sign_u*(v1-v0)


@cuda.jit(device=True)
def gauss_interval(history, sid, normal, a, b, c, d, sign_u, sign_v,
                   corner_bc, corner_ad, left, right, time, dt, available, order, invalid, terms):
    if right<=left:
        return
    n = 2 if order==4 else 4
    for i in range(n):
        node = G4[i] if order==4 else G8[i]
        w = .5*(W4[i] if order==4 else W8[i])
        radial_node(history,sid,normal,a,b,c,d,sign_u,sign_v,corner_bc,corner_ad,
                    left,right,.5*(1.-node),w,time,dt,available,invalid,terms)
        radial_node(history,sid,normal,a,b,c,d,sign_u,sign_v,corner_bc,corner_ad,
                    left,right,.5*(1.+node),w,time,dt,available,invalid,terms)


@cuda.jit(device=True)
def clock_segments(history, sid, normal, a, b, c, d, sign_u, sign_v,
                   corner_bc, corner_ad, left, right, time, dt, available, order, invalid, terms):
    # The union of half-step J-value and integer-step J-derivative knots.
    if right<=left:
        return
    next_knot = int(math.floor(2.*(time-left)/dt))
    last_knot = max(0,int(math.ceil(2.*(time-right)/dt)))
    for k in range(next_knot,last_knot-1,-1):
        cut = time-.5*k*dt
        if left<cut<right:
            gauss_interval(history,sid,normal,a,b,c,d,sign_u,sign_v,corner_bc,corner_ad,
                           left,cut,time,dt,available,order,invalid,terms)
            left = cut
    gauss_interval(history,sid,normal,a,b,c,d,sign_u,sign_v,corner_bc,corner_ad,
                   left,right,time,dt,available,order,invalid,terms)


@cuda.jit(device=True)
def rectangle(history, sid, normal, u, v, hu, hv, time, dt, available,
              first, last, order, invalid, terms):
    unear = max(abs(u)-.5*hu,0.)
    vnear = max(abs(v)-.5*hv,0.)
    ufar, vfar = abs(u)+.5*hu, abs(v)+.5*hv
    n2 = normal*normal
    near = math.sqrt(n2+unear*unear+vnear*vnear)
    far = min(time,math.sqrt(n2+ufar*ufar+vfar*vfar))
    if far<=near or not has_history(first,last,near,far,time,dt):
        return
    if near<=1e-19:
        cuda.atomic.add(invalid,1,1)
        return
    for quadrant in range(4):
        su = 1. if quadrant<2 else -1.
        sv = 1. if quadrant%2==0 else -1.
        a, b = max(su*u-.5*hu,0.), su*u+.5*hu
        c, d = max(sv*v-.5*hv,0.), sv*v+.5*hv
        if b<=a or d<=c:
            continue
        start = math.sqrt(n2+a*a+c*c)
        end = min(time,math.sqrt(n2+b*b+d*d))
        if end<=start or not has_history(first,last,start,end,time,dt):
            continue
        bc = math.sqrt(n2+b*b+c*c)
        ad = math.sqrt(n2+a*a+d*d)
        middle1, middle2 = min(end,min(bc,ad)), min(end,max(bc,ad))
        clock_segments(history,sid,normal,a,b,c,d,su,sv,bc,ad,start,middle1,
                       time,dt,available,order,invalid,terms)
        clock_segments(history,sid,normal,a,b,c,d,su,sv,bc,ad,middle1,middle2,
                       time,dt,available,order,invalid,terms)
        clock_segments(history,sid,normal,a,b,c,d,su,sv,bc,ad,middle2,end,
                       time,dt,available,order,invalid,terms)


@cuda.jit
def sum_face(history, first, last, nodes, slots, points, ny, nz, lx, ly, lz, hx, hy, hz,
             axis, time, dt, available, order, answer, invalid):
    tiles = (nodes.size+THREADS-1)//THREADS
    observer, tile = cuda.blockIdx.x//tiles, cuda.blockIdx.x%tiles
    lane = cuda.threadIdx.x
    k = tile*THREADS+lane
    values = cuda.local.array(3,dtype=float64)
    for i in range(3):
        values[i] = 0.
    if k<nodes.size:
        sid = slots[k]
        x,y,z = center_relative(nodes[k],ny,nz,lx,ly,lz,hx,hy,hz,points,observer,axis)
        if axis==0:
            normal,u,v,hu,hv = abs(x),y,z,hy,hz
        elif axis==1:
            normal,u,v,hu,hv = abs(y),z,x,hz,hx
        else:
            normal,u,v,hu,hv = abs(z),x,y,hx,hy
        if order:
            rectangle(history,sid,normal,u,v,hu,hv,time,dt,available,
                      first[sid],last[sid],order,invalid,values)
        else:
            r = math.sqrt(normal*normal+u*u+v*v)
            if has_history(first[sid],last[sid],r,r,time,dt):
                j,dj = pair_value(history,sid,3,r,time,dt,available,invalid)
                if j!=0. or dj!=0.:
                    mag = (j/r+dj)/(r*r)
                    values[0],values[1],values[2] = -dj/r,-v*mag,u*mag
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
                cuda.atomic.add(answer,(observer,i),block[i,0])


@cuda.jit
def sum_rho(history, nodes, slots, points, ny, nz, lx, ly, lz, hx, hy, hz,
            time, dt, available, answer, invalid):
    k = cuda.grid(1)
    if k>=nodes.size*points.shape[0]:
        return
    index, observer = k//points.shape[0], k%points.shape[0]
    x,y,z = center_relative(nodes[index],ny,nz,lx,ly,lz,hx,hy,hz,points,observer,-1)
    r = math.sqrt(x*x+y*y+z*z)
    q,dq = pair_value(history,slots[index],0,r,time,dt,available,invalid)
    if q!=0. or dq!=0.:
        value = (q/r+dq)/(r*r)
        cuda.atomic.add(answer,(observer,0),x*value)
        cuda.atomic.add(answer,(observer,1),y*value)
        cuda.atomic.add(answer,(observer,2),z*value)
