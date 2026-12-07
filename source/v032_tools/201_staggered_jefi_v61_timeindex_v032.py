#!/usr/bin/env python3
"""Experimental staggered-current Jefimenko overlay with frozen v6.1 time semantics.

The spatial current layout follows the native Yee-like faces used by the
charge-conserving CIC reference, but retarded indexing and backward d/dt are
*intentionally* kept identical to the v6.1 production kernel.  This is crucial:
MAS v1.1.0 contains a different retarded interpolation/indexing convention and
must not be copied wholesale into the certified branch.
"""
from __future__ import annotations
import math
import numpy as np
from numba import cuda


@cuda.jit(device=True, inline=True)
def _real_position(i, d, left):
    return i*d + 0.5*d + left


@cuda.jit(device=True, inline=True)
def retarded_time_index_v61(t, dr, dt, length, c):
    """Byte-for-byte mathematical convention of v6.1 production retarded index."""
    tr = t - dr/c
    if tr < 0.0:
        return -1
    ti = int(math.floor(tr/dt) % length)
    if ti == length - 1:
        return 0
    return ti + 1


@cuda.jit
def staggered_current_atomic_v61(
    Jx_hist, Jy_hist, Jz_hist,
    length, dt, t,
    nx_s, ny_s, nz_s,
    total_o, nx_o, ny_o, nz_o,
    dx_o, dy_o, dz_o,
    dx_s, dy_s, dz_s,
    lx_o, ly_o, lz_o,
    lx_s, ly_s, lz_s,
    GEx, GEy, GEz, GBx, GBy, GBz,
    c,
):
    """Add only the current-dependent Jefimenko terms at true face locations.

    One thread owns one (observation, face-current sample) pair.  Accumulation
    strategy is deliberately simple and correctness-first; no Phase-B tiling or
    block reduction is attempted here.
    """
    pair = cuda.grid(1)
    total_jx = (nx_s + 1) * ny_s * nz_s
    total_jy = nx_s * (ny_s + 1) * nz_s
    total_jz = nx_s * ny_s * (nz_s + 1)
    total_f = total_jx + total_jy + total_jz
    total_pairs = total_o * total_f
    if pair >= total_pairs:
        return

    io = pair // total_f
    sf = pair - io*total_f
    ko = io % nz_o
    ro = io // nz_o
    jo = ro % ny_o
    io_x = ro // ny_o
    xo = _real_position(io_x, dx_o, lx_o)
    yo = _real_position(jo, dy_o, ly_o)
    zo = _real_position(ko, dz_o, lz_o)

    # Jx: (nx+1,ny,nz), x on face; y/z at cell centres.
    if sf < total_jx:
        s = sf
        k = s % nz_s; r = s // nz_s; j = r % ny_s; i = r // ny_s
        xs = lx_s + i*dx_s
        ys = ly_s + (j+0.5)*dy_s
        zs = lz_s + (k+0.5)*dz_s
        rx=xo-xs; ry=yo-ys; rz=zo-zs; r2=rx*rx+ry*ry+rz*rz
        if r2 <= 1.0e-38: return
        rr=math.sqrt(r2); idx=retarded_time_index_v61(t,rr,dt,length,c)
        if idx < 0: return
        im = length-1 if idx == 0 else idx-1
        J=Jx_hist[idx,s]; dJ=(J-Jx_hist[im,s])/dt
        cuda.atomic.add(GEx,io,-dJ/(rr*c*c))
        cuda.atomic.add(GBy,io, rz*J/(rr**3) + rz*dJ/(rr*rr*c))
        cuda.atomic.add(GBz,io,-ry*J/(rr**3) - ry*dJ/(rr*rr*c))
        return

    sf -= total_jx
    # Jy: (nx,ny+1,nz)
    if sf < total_jy:
        s=sf
        k=s%nz_s; r=s//nz_s; j=r%(ny_s+1); i=r//(ny_s+1)
        xs=lx_s+(i+0.5)*dx_s
        ys=ly_s+j*dy_s
        zs=lz_s+(k+0.5)*dz_s
        rx=xo-xs; ry=yo-ys; rz=zo-zs; r2=rx*rx+ry*ry+rz*rz
        if r2 <= 1.0e-38: return
        rr=math.sqrt(r2); idx=retarded_time_index_v61(t,rr,dt,length,c)
        if idx < 0: return
        im=length-1 if idx==0 else idx-1
        J=Jy_hist[idx,s]; dJ=(J-Jy_hist[im,s])/dt
        cuda.atomic.add(GEy,io,-dJ/(rr*c*c))
        cuda.atomic.add(GBx,io,-rz*J/(rr**3) - rz*dJ/(rr*rr*c))
        cuda.atomic.add(GBz,io, rx*J/(rr**3) + rx*dJ/(rr*rr*c))
        return

    # Jz: (nx,ny,nz+1)
    s=sf-total_jy
    if s >= total_jz: return
    k=s%(nz_s+1); r=s//(nz_s+1); j=r%ny_s; i=r//ny_s
    xs=lx_s+(i+0.5)*dx_s
    ys=ly_s+(j+0.5)*dy_s
    zs=lz_s+k*dz_s
    rx=xo-xs; ry=yo-ys; rz=zo-zs; r2=rx*rx+ry*ry+rz*rz
    if r2 <= 1.0e-38: return
    rr=math.sqrt(r2); idx=retarded_time_index_v61(t,rr,dt,length,c)
    if idx < 0: return
    im=length-1 if idx==0 else idx-1
    J=Jz_hist[idx,s]; dJ=(J-Jz_hist[im,s])/dt
    cuda.atomic.add(GEz,io,-dJ/(rr*c*c))
    cuda.atomic.add(GBx,io, ry*J/(rr**3) + ry*dJ/(rr*rr*c))
    cuda.atomic.add(GBy,io,-rx*J/(rr**3) - rx*dJ/(rr*rr*c))


def _spec_tuple(spec):
    return (tuple(map(int,spec['shape'])), tuple(map(float,spec['spacing'])),
            tuple(map(float,spec['left_boundary'])))


class StaggeredJefimenkoV61:
    """Read-only experimental source-layout wrapper around v6.1 EMsolver.

    rho and d(rho)/dt are still computed by the real production cell-centred
    kernel with zero centre-current histories.  Only J and dJ/dt are added by
    the native staggered-face kernel above.  Histories may be stored without
    evaluating fields, which is useful for real-history qualification.
    """
    def __init__(self, cp, EMsolver, source_spec, obs_spec, dt, history_len,
                 threads=128, epsilon0=1.0, c=1.0):
        self.cp=cp; self.dt=float(dt); self.history_len=int(history_len); self.threads=int(threads)
        (sshape,ssp,sleft)=_spec_tuple(source_spec); (oshape,osp,oleft)=_spec_tuple(obs_spec)
        self.source_spec=source_spec; self.obs_spec=obs_spec
        self.nx,self.ny,self.nz=sshape; self.nxo,self.nyo,self.nzo=oshape
        self.total_o=int(np.prod(oshape)); self.total_s=int(np.prod(sshape))
        self.total_jx=(self.nx+1)*self.ny*self.nz
        self.total_jy=self.nx*(self.ny+1)*self.nz
        self.total_jz=self.nx*self.ny*(self.nz+1)
        self.total_faces=self.total_jx+self.total_jy+self.total_jz
        self.base=EMsolver(self.history_len,*oshape,*sshape,*osp,*oleft,*ssp,*sleft,
                           self.dt,float(epsilon0),float(c),0)
        self.c=float(c)
        self.Jx_face_GPU=cp.zeros((self.history_len,self.total_jx),dtype=cp.float64)
        self.Jy_face_GPU=cp.zeros((self.history_len,self.total_jy),dtype=cp.float64)
        self.Jz_face_GPU=cp.zeros((self.history_len,self.total_jz),dtype=cp.float64)
        self.zero_center=cp.zeros(self.total_s,dtype=cp.float64)
        self.last_tick=-1

    def store_tick(self,tick,rho,jx,jy,jz):
        tick=int(tick); idx=tick%self.history_len
        self.base.rho_GPU[idx]=self.cp.asarray(rho,dtype=self.cp.float64).reshape(-1)
        self.Jx_face_GPU[idx]=self.cp.asarray(jx,dtype=self.cp.float64).reshape(-1)
        self.Jy_face_GPU[idx]=self.cp.asarray(jy,dtype=self.cp.float64).reshape(-1)
        self.Jz_face_GPU[idx]=self.cp.asarray(jz,dtype=self.cp.float64).reshape(-1)
        self.last_tick=max(self.last_tick,tick)

    def load_histories(self,rho_hist,jx_hist,jy_hist,jz_hist,last_tick):
        n=min(len(rho_hist),self.history_len)
        self.base.rho_GPU[:n]=self.cp.asarray(rho_hist[:n]).reshape(n,self.total_s)
        self.Jx_face_GPU[:n]=self.cp.asarray(jx_hist[:n]).reshape(n,self.total_jx)
        self.Jy_face_GPU[:n]=self.cp.asarray(jy_hist[:n]).reshape(n,self.total_jy)
        self.Jz_face_GPU[:n]=self.cp.asarray(jz_hist[:n]).reshape(n,self.total_jz)
        self.last_tick=int(last_tick)

    def evaluate_at_tick(self,tick,rho,jx,jy,jz):
        tick=int(tick)
        self.store_tick(tick,rho,jx,jy,jz)
        # Frozen production charge and d(rho)/dt terms; centre J histories stay zero.
        self.base.time_tick=tick
        self.base.Jefimenko_solver(self.cp.asarray(rho).reshape(-1),self.zero_center,self.zero_center,self.zero_center)
        charge=list(self.base.acquire_EB_field())
        raw=[self.cp.zeros(self.total_o,dtype=self.cp.float64) for _ in range(6)]
        pairs=self.total_o*self.total_faces
        blocks=(pairs+self.threads-1)//self.threads
        staggered_current_atomic_v61[blocks,self.threads](
            self.Jx_face_GPU,self.Jy_face_GPU,self.Jz_face_GPU,
            self.history_len,self.dt,float(tick)*self.dt,
            self.nx,self.ny,self.nz,
            self.total_o,self.nxo,self.nyo,self.nzo,
            *map(float,self.obs_spec['spacing']),*map(float,self.source_spec['spacing']),
            *map(float,self.obs_spec['left_boundary']),*map(float,self.source_spec['left_boundary']),
            *raw,self.c)
        out=[]
        for k in range(3): out.append(charge[k] + raw[k]*self.base.coeff_E)
        for k in range(3,6): out.append(charge[k] + raw[k]*self.base.coeff_B)
        return out

    def acquire_numpy(self,fields):
        return np.stack([self.cp.asnumpy(x).reshape(-1) for x in fields],axis=-1)


def _obs_positions(spec):
    sh=np.asarray(spec['shape'],int); h=np.asarray(spec['spacing'],float); left=np.asarray(spec['left_boundary'],float)
    axes=[left[d]+(np.arange(sh[d])+0.5)*h[d] for d in range(3)]
    X,Y,Z=np.meshgrid(*axes,indexing='ij'); return np.stack([X,Y,Z],axis=-1).reshape(-1,3)


def _cell_positions(spec):
    return _obs_positions(spec)


def _face_positions(spec,axis):
    nx,ny,nz=map(int,spec['shape']); dx,dy,dz=map(float,spec['spacing']); lx,ly,lz=map(float,spec['left_boundary'])
    if axis==0:
        xs=lx+np.arange(nx+1)*dx; ys=ly+(np.arange(ny)+.5)*dy; zs=lz+(np.arange(nz)+.5)*dz
    elif axis==1:
        xs=lx+(np.arange(nx)+.5)*dx; ys=ly+np.arange(ny+1)*dy; zs=lz+(np.arange(nz)+.5)*dz
    else:
        xs=lx+(np.arange(nx)+.5)*dx; ys=ly+(np.arange(ny)+.5)*dy; zs=lz+np.arange(nz+1)*dz
    X,Y,Z=np.meshgrid(xs,ys,zs,indexing='ij'); return np.stack([X,Y,Z],axis=-1).reshape(-1,3)


def _idx_v61_numpy(t, dr, dt, L, c=1.0):
    tr=t-dr/c; valid=tr>=0.0
    idx=np.zeros(dr.shape,dtype=np.int64)
    ti=(np.floor(np.maximum(tr,0.0)/dt).astype(np.int64)%L)
    idx[:]=(ti+1)%L
    return valid,idx


def cpu_direct_reference_v61(rho_hist,jx_hist,jy_hist,jz_hist,source_spec,obs_spec,dt,tick,
                              epsilon0=1.0,c=1.0):
    """Independent NumPy direct sum for a small spatial/history slice.

    Uses the frozen v6.1 lower/plus-one retarded index and one-step backward
    derivative exactly; intended only as an implementation reference for the
    mini-domain audit, not as a new physics formula.
    """
    # Histories may arrive either already flattened as (L, Nsource) or as
    # native spatial arrays, e.g. rho=(L,nx,ny,nz),
    # Jx=(L,nx+1,ny,nz), etc.  The direct-sum code below indexes flattened
    # source samples, so flatten ONLY the spatial dimensions and preserve time.
    rhoh=np.asarray(rho_hist,float)
    jxh=np.asarray(jx_hist,float)
    jyh=np.asarray(jy_hist,float)
    jzh=np.asarray(jz_hist,float)
    if min(rhoh.ndim,jxh.ndim,jyh.ndim,jzh.ndim) < 2:
        raise ValueError('history arrays must have a leading time dimension')
    L=int(rhoh.shape[0])
    if not (jxh.shape[0] == L and jyh.shape[0] == L and jzh.shape[0] == L):
        raise ValueError('rho/J history time dimensions do not match')
    rhoh=rhoh.reshape(L,-1)
    jxh=jxh.reshape(L,-1)
    jyh=jyh.reshape(L,-1)
    jzh=jzh.reshape(L,-1)

    t=float(tick)*float(dt); obs=_obs_positions(obs_spec)
    cells=_cell_positions(source_spec); faces=[_face_positions(source_spec,a) for a in range(3)]
    expected=(len(cells),len(faces[0]),len(faces[1]),len(faces[2]))
    actual=(rhoh.shape[1],jxh.shape[1],jyh.shape[1],jzh.shape[1])
    if actual != expected:
        raise ValueError(f'history/source spatial-size mismatch: actual={actual} expected={expected}')
    dx,dy,dz=map(float,source_spec['spacing']); vol=dx*dy*dz
    ce=vol/(4.0*math.pi*float(epsilon0)); cb=-vol/(4.0*math.pi*float(epsilon0)*float(c)**2)
    out=np.zeros((len(obs),6),float)
    src_idx=np.arange(len(cells),dtype=np.int64)
    for io,ro in enumerate(obs):
        R=ro[None,:]-cells; dr=np.linalg.norm(R,axis=1); ok=(dr>1e-19)
        valid,idx=_idx_v61_numpy(t,dr,float(dt),L,float(c)); ok &= valid
        if np.any(ok):
            ids=src_idx[ok]; ri=idx[ok]; rim=(ri-1)%L; rr=dr[ok]; RV=R[ok]
            rho=rhoh[ri,ids]; rhom=rhoh[rim,ids]; drho=(rho-rhom)/float(dt)
            invr3=1.0/(rr**3); invr2c=1.0/(rr**2*float(c))
            out[io,0:3]+=ce*np.sum(RV*(rho*invr3 + drho*invr2c)[:,None],axis=0)
        # face-current pieces, one component at its native position.
        for axis,(hist,pos) in enumerate(zip((jxh,jyh,jzh),faces)):
            R=ro[None,:]-pos; dr=np.linalg.norm(R,axis=1); ok=(dr>1e-19)
            valid,idx=_idx_v61_numpy(t,dr,float(dt),L,float(c)); ok &= valid
            if not np.any(ok): continue
            ids=np.arange(len(pos),dtype=np.int64)[ok]; ri=idx[ok]; rim=(ri-1)%L; rr=dr[ok]; RV=R[ok]
            J=hist[ri,ids]; dJ=(J-hist[rim,ids])/float(dt)
            out[io,axis]+=ce*np.sum(-dJ/(rr*float(c)**2))
            if axis==0:
                out[io,4]+=cb*np.sum(RV[:,2]*J/rr**3 + RV[:,2]*dJ/(rr**2*float(c)))
                out[io,5]+=cb*np.sum(-RV[:,1]*J/rr**3 - RV[:,1]*dJ/(rr**2*float(c)))
            elif axis==1:
                out[io,3]+=cb*np.sum(-RV[:,2]*J/rr**3 - RV[:,2]*dJ/(rr**2*float(c)))
                out[io,5]+=cb*np.sum(RV[:,0]*J/rr**3 + RV[:,0]*dJ/(rr**2*float(c)))
            else:
                out[io,3]+=cb*np.sum(RV[:,1]*J/rr**3 + RV[:,1]*dJ/(rr**2*float(c)))
                out[io,4]+=cb*np.sum(-RV[:,0]*J/rr**3 - RV[:,0]*dJ/(rr**2*float(c)))
    return out


def compare_six(candidate,reference,rel_tol=1e-10,abs_tol=1e-12,norm_floor=1e-14):
    a=np.asarray(candidate,float); b=np.asarray(reference,float)
    if a.shape!=b.shape or a.shape[-1]!=6: raise ValueError(f'field shape mismatch {a.shape} {b.shape}')
    names=['Ex','Ey','Ez','Bx','By','Bz']; rows=[]; passed=True
    for k,n in enumerate(names):
        d=a[:,k]-b[:,k]; rn=float(np.linalg.norm(b[:,k])); cn=float(np.linalg.norm(a[:,k])); ma=float(np.max(np.abs(d)))
        rel=float(np.linalg.norm(d)/max(rn,1e-300))
        ok=(rel<=rel_tol) if rn>norm_floor else (ma<=abs_tol)
        passed &= bool(ok)
        rows.append({'component':n,'reference_norm':rn,'candidate_norm':cn,'relative_l2':rel,'max_abs':ma,'pass':bool(ok),
                     'criterion':'relative_l2' if rn>norm_floor else 'absolute'})
    return rows,bool(passed)
