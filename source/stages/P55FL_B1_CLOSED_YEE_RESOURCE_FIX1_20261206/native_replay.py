"""Frozen-function replay adapters copied from P55BE FIX1; source and query kernel are stock."""
import numpy as np
from common import QualityFailure, EvidenceConflict as ExistingEvidence

TF = 4


def axes(spec):
    return [np.arange(n)*d+d/2+lo for n,d,lo in zip(spec['shape'],spec['spacing'],spec['left_boundary'])]


def cartesian(spec):
    return np.stack(np.meshgrid(*axes(spec),indexing='ij'),axis=-1).reshape(-1,3)


def boundary_indices(spec,geom):
    xyz=axes(spec)
    shape=tuple(spec['shape'])
    indices=[np.arange(n) for n in shape]
    for face in range(6):
        axis=face//2
        which=0 if face%2==0 else -1
        sel=[col if j!=axis else col[[which]] for j,col in enumerate(indices)]
        trip=np.stack(np.meshgrid(*sel,indexing='ij'),axis=-1).reshape(-1,3)
        pos=np.column_stack([x[trip[:,j]] for j,x in enumerate(xyz)])
        a,b=geom['face_offsets'][face:face+2]
        np.testing.assert_allclose(pos,geom['xyz'][a:b],atol=2e-14,rtol=0)
        n=np.eye(3)[axis]*(1 if face%2 else -1)
        if not np.all(geom['normal'][a:b]==n):
            raise ExistingEvidence('Boundary normals disagree with stock mapper')
    all_idx=np.arange(int(np.prod(shape))).reshape(shape)
    faces=np.r_[all_idx[0].ravel(),all_idx[-1].ravel(),all_idx[:,0].ravel(),
                all_idx[:,-1].ravel(),all_idx[:,:,0].ravel(),all_idx[:,:,-1].ravel()]
    return np.unique(faces)


def allocate(EMsolver,source,observer,dt,slots):
    return EMsolver(slots,*observer['shape'],*source['shape'],
                    *observer['spacing'],*observer['left_boundary'],
                    *source['spacing'],*source['left_boundary'],dt,1.,1.,0)


def native_query(cp,kernel,s,tick):
    out=[cp.zeros(s.total_grid_o,dtype=cp.float64) for _ in range(6)]
    kernel[s.blockspergrid_all,s.threadsperblock](
        s.rho_GPU,s.Jx_GPU,s.Jy_GPU,s.Jz_GPU,
        s.len_time_snapshots,tick%s.len_time_snapshots,s.dt,tick*s.dt,
        s.total_grid_o,s.total_grid_s,
        s.x_grid_size_o,s.y_grid_size_o,s.z_grid_size_o,
        s.x_grid_size_s,s.y_grid_size_s,s.z_grid_size_s,
        s.dx_o,s.dy_o,s.dz_o,s.dx_s,s.dy_s,s.dz_s,
        s.x_left_boundary_o,s.y_left_boundary_o,s.z_left_boundary_o,
        s.x_left_boundary_s,s.y_left_boundary_s,s.z_left_boundary_s,
        *out,s.coeff_E,s.coeff_B,s.c,s.all_grids,s.is_electrostatic)
    return np.column_stack([cp.asnumpy(v*coeff) for v,coeff in zip(out,[s.coeff_E]*3+[s.coeff_B]*3)])


def native_arrays(s):
    return (s.rho_GPU,s.Jx_GPU,s.Jy_GPU,s.Jz_GPU)


def store_interval(cp,s,coarse_index,previous,current,indices):
    arrays=native_arrays(s)
    for r in range(1,TF+1):
        a=r/TF
        vals=cp.asarray((1-a)*previous+a*current)
        k=(coarse_index-1)*TF+r
        for i,hist in enumerate(arrays):
            hist[k,indices]=vals[i]


def control(cp,EMsolver,kernel,Mutable,root,gpu):
    # Same kernel, a genuinely time-varying nonzero test signal, and the
    # original provisional/corrected streaming history as the comparator.
    src={'shape':(2,3,2),'spacing':(.004,)*3,'left_boundary':(0.,)*3}
    obs={'shape':(1,2,1),'spacing':(.02,)*3,'left_boundary':(.122,.0131,.0167)}
    dt=.02;final=13
    online=Mutable(src,obs,dt,TF,root,gpu,history_coarse=final+4)
    offline=allocate(EMsolver,src,obs,dt/TF,TF*final+1)
    rng=np.random.default_rng(5534)
    signal=rng.normal(size=(final+1,4,12))
    signal[0]=0.
    for i in range(1,len(signal)):
        store_interval(cp,offline,i,signal[i-1],signal[i],slice(None))
    dynamic=[online.initial_field]
    for a in signal[:-1]:
        rho=a[0].reshape(src['shape'])
        J=a[1:].T.reshape(src['shape']+(3,))
        dynamic.append(online.advance_with_finalized(rho,J))
    dynamic=np.asarray(dynamic)
    replay=np.asarray([native_query(cp,kernel,offline,i*TF) for i in range(len(dynamic))])
    if not np.isfinite(replay).all() or np.linalg.norm(dynamic)<1e-14 or not np.allclose(replay,dynamic,atol=1e-12,rtol=1e-8):
        raise QualityFailure('Offline/stock finalized streaming control failed')
    return {'nonzero_fixture_output':True,'sample_frames':len(dynamic),
            'offline_vs_stock_online_max_abs':float(np.max(abs(replay-dynamic)))}


def mapped_boundary(mapper,sig,indices,index):
    if not np.isfinite(sig).all():
        raise QualityFailure('Nonfinite surface rows at '+str(index))
    rho,J=mapper.map_one(sig)
    if not np.isfinite(rho).all() or not np.isfinite(J).all():
        raise QualityFailure('Nonfinite mapper output')
    if np.any(rho[1:-1,1:-1,1:-1]!=0) or np.any(J[1:-1,1:-1,1:-1]!=0):
        raise QualityFailure('Stock mapper produced nonzero volume interior')
    data=np.vstack((rho.reshape(-1)[indices],J.reshape(-1,3)[indices].T))
    expected=mapper.tangent_project(sig)*mapper.aw[:,None]
    integral=data.sum(axis=1)*mapper.volume
    err=abs(integral-expected.sum(axis=0))
    scale=np.abs(expected).sum(axis=0)
    if np.any(err>1e-11*scale+1e-15):
        raise QualityFailure('Stock mapper integral check failed')
    return data,{'saved_index':index,'abs_Q_J_integral_difference':err,'abs_Q_J_budget':scale}
