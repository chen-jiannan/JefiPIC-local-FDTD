"""Independent Cartesian integration for a small all-orientation kernel test."""

import numpy as np

from kit import QualityError, metrics

from dz_case import parity
from dz_query import Query, native_shapes


def sample(history,t,r,dt,axis,available):
    z = (t-r)/dt
    valid = z>=0.
    z = z[valid]
    shift_j, shift_d = (0.,.5) if axis<0 else (.5,1.)
    zv,zd = z+shift_j,z+shift_d
    lo_j,lo_d = np.floor(zv).astype(np.int64),np.floor(zd).astype(np.int64)
    if np.any(lo_j+1>available) or np.any(lo_d+1>available):
        raise ValueError('Control requires a future source row')
    eps_j,eps_d = zv-lo_j,zd-lo_d
    j = (1.-eps_j)*history[lo_j]+eps_j*history[lo_j+1]
    dj = ((1.-eps_d)*(history[lo_d]-history[lo_d-1])
          +eps_d*(history[lo_d+1]-history[lo_d]))/dt
    return valid,j,dj


def cartesian(spec,hist,points,t,dt,available):
    """Vectorized composite tensor Gauss rule in source-plane coordinates."""
    shape,left,spacing = spec
    roots,w = np.polynomial.legendre.leggauss(4)
    panels = 48
    nodes = ((np.arange(panels)[:,None]+.5+.5*roots)/panels-.5).ravel()
    weights = np.tile(w/(2*panels),panels)
    uv = np.stack(np.meshgrid(nodes,nodes,indexing='ij'),axis=-1).reshape(-1,2)
    face_weights = np.outer(weights,weights).ravel()
    out = np.zeros((len(points),6))
    const = np.prod(spacing)/(4*np.pi)
    for axis,data,layout in zip((-1,0,1,2),hist,native_shapes(shape)):
        ijk = np.column_stack(np.unravel_index(np.arange(data.shape[1]),layout))
        centers = left+(ijk+.5*(np.arange(3)!=axis))*spacing
        offsets = np.zeros((len(uv),3)) if axis>=0 else np.zeros((1,3))
        if axis>=0:
            tangent = [(axis+1)%3,(axis+2)%3]
            offsets[:,tangent] = uv*spacing[tangent]
        for sid in np.flatnonzero(np.any(data!=0.,axis=0)):
            for index,p in enumerate(points):
                rv = p-centers[sid]-offsets
                r = np.linalg.norm(rv,axis=1)
                good,j,dj = sample(data[:,sid],t,r,dt,axis,available)
                r = r[good]
                if axis<0:
                    out[index,:3] += const*np.sum(rv[good]*(j/r**3+dj/r**2)[:,None],axis=0)
                else:
                    wt = face_weights[good]
                    out[index,axis] -= const*np.sum(wt*dj/r)
                    mag = wt*(j/r**3+dj/r**2)
                    out[index,3+tangent[0]] -= const*np.sum(rv[good,tangent[1]]*mag)
                    out[index,3+tangent[1]] += const*np.sum(rv[good,tangent[0]]*mag)
    return out


def small_control(cp):
    shape,left,spacing = (2,2,1),np.array([.12,.04,.08]),np.array([.009,.012,.017])
    specs = (shape,left,spacing)
    points = np.array([[.174,.048,.088],[.126,.097,.087],[.127,.049,.142],[.088,.016,.10]])
    dt = .003
    rng = np.random.default_rng(55030)
    hist, first, last, slots = [],[],[],[]
    for layout in native_shapes(shape):
        n = int(np.prod(layout))
        data = rng.normal(size=(62,n))
        data[:3] = data[-2:] = 0.
        data[:,1::2] = 0.
        hist.append(data)
        slots.append(np.flatnonzero(np.any(data!=0.,axis=0)))
        first.append(cp.asarray(np.where(np.any(data!=0.,axis=0),3,62).astype(np.int16)))
        last.append(cp.asarray(np.where(np.any(data!=0.,axis=0),59,-1).astype(np.int16)))
    query = Query(cp,*specs,[cp.asarray(a) for a in hist],first,last,slots,dt)
    reference = cartesian(specs,hist,points,26*dt,dt,26)
    g4 = query.evaluate(points,26,26,4)
    g8 = query.evaluate(points,26,26,8)
    rotate = (2,0,1)
    rotated = query.evaluate(points,26,26,4,rotate)
    expected_rotation = g4[:,list(rotate)+[k+3 for k in rotate]]
    quality = {'G4_vs_independent_Cartesian':metrics(g4,reference),
               'G8_vs_independent_Cartesian':metrics(g8,reference),
               'cyclic_rotation':parity(rotated,expected_rotation)}
    for k in ('E','B'):
        if (quality['G4_vs_independent_Cartesian'][k]['relative_L2']>=5e-4
                or quality['G8_vs_independent_Cartesian'][k]['relative_L2']>=2e-4):
            raise QualityError(f'Angle-integrated patch fails independent Cartesian {k} fixture')
    if not quality['cyclic_rotation']['pass'] or np.any(query.evaluate(points,0,0,4)):
        raise QualityError('Rotation/zero-time kernel control failed')
    return quality
