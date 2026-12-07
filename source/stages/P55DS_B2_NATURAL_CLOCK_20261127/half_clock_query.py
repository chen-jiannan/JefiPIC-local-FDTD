"""Six-component native-half queries and independent same-source controls."""

import numpy as np

from kit import DT, QualityError, dump, metrics, same


class Retarded:
    def __init__(self, cp, source, history, dt):
        self.cp, self.source, self.history, self.dt = cp, source, history, dt
        coefficient = float(np.prod(source['spacing']))/(4*np.pi)
        self.scale = np.array([coefficient]*3 + [-coefficient]*3)
        self.indices = {}

    def evaluate(self, obs, tick, ids, available, selected=None):
        from native_reduce_kernel import (REDUCTION_THREADS, block_count,
                                          staggered_current_support_reduce_half)
        from rho_half_kernel import rho_half

        src, cp = self.source, self.cp
        full_size = int(np.prod(obs['shape']))
        if selected is None:
            if full_size not in self.indices:
                self.indices[full_size] = cp.arange(full_size,dtype=cp.int64)
            selected = self.indices[full_size]
        n = int(selected.size)
        fields = [cp.zeros(n,dtype=cp.float64) for _ in range(6)]
        invalid = cp.zeros(1,dtype=cp.int64)
        time = int(tick)*self.dt
        pairs = n*int(ids[0].size)
        if pairs:
            rho_half[(pairs+31)//32,32](self.history[0],ids[0],selected,*src['shape'][1:],*obs['shape'][1:],
                *src['spacing'],*obs['spacing'],*src['left_boundary'],*obs['left_boundary'],
                self.dt,time,available,*fields[:3],invalid)
        blocks = block_count(n,ids[1:])
        if blocks:
            staggered_current_support_reduce_half[blocks,REDUCTION_THREADS](
                *self.history[1:],self.dt,time,available,*src['shape'][1:],selected,*obs['shape'][1:],
                *obs['spacing'],*src['spacing'],*obs['left_boundary'],*src['left_boundary'],
                *ids[1:],*fields,invalid)
        bad = int(cp.asnumpy(invalid)[0])
        if bad:
            raise QualityError(f'{bad} incident pairs need unavailable source rows at tick {tick}, available={available}')
        values = cp.asnumpy(cp.stack(fields,axis=1))*self.scale
        if not np.isfinite(values).all():
            raise QualityError('Nonfinite six-component form of the natural half-step query')
        return values


def control(cp):
    """Check all six CUDA outputs on independently evaluated nonzero cell/face histories."""
    from clock_model import direct_fields

    source = {'shape':(2,3,2),'spacing':(.01,)*3,'left_boundary':(.002,.003,.004)}
    obs = {'shape':(1,3,2),'spacing':(.02,)*3,'left_boundary':(.08,.07,.06)}

    def coordinates(spec, face=None):
        axes = [left+(np.arange(n+int(axis==face))+(0. if axis==face else .5))*h
                for axis,(n,h,left) in enumerate(zip(spec['shape'],spec['spacing'],spec['left_boundary']))]
        return np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)

    xyz = [coordinates(source), *(coordinates(source,axis) for axis in range(3))]
    points = coordinates(obs)
    indices = np.array([0,2,5],dtype=np.int64)
    requested = cp.asarray(indices)
    rng = np.random.default_rng(55_400_028)
    history = [rng.normal(size=(64,len(locations))) for locations in xyz]
    for a in history:
        a[:,1] = 0.
        a[-1] = 0.
    ids = [cp.asarray(np.flatnonzero(np.any(a!=0.,axis=0)),dtype=cp.int64) for a in history]
    query = Retarded(cp,source,[cp.asarray(a) for a in history],.01)
    result = []
    dt = .01
    for tick in (0,11,20,45):
        expected = direct_fields(history,xyz,points,dt,tick*dt,.01,3,62)[:,:6]
        actual = query.evaluate(obs,tick,ids,62)
        subset = query.evaluate(obs,tick,ids,62,requested)
        if not (np.allclose(actual,expected,rtol=1e-10,atol=1e-12) and
                np.allclose(subset,expected[indices],rtol=1e-10,atol=1e-12)):
            raise QualityError('Native-half six-field device query failed the independent NumPy control')
        result.append({'tick':tick,'full_max_abs':float(np.max(np.abs(actual-expected))),
                       'selected_max_abs':float(np.max(np.abs(subset-expected[indices])))})
    return result


def pre_local_checks(out, current, times, points, wall, dr, dq, ay, av, steps):
    same(points,dr['points'])
    same(times,dr['times'])
    fixed = -wall[...,0]
    archived = dr['field_normal'][1]
    difference = np.abs(fixed-archived)
    ratio = float(np.max(difference/(1e-10+2e-6*np.abs(archived))))
    np.savez_compressed(out/'PRE_LOCAL_WALL.npz',times=times,points=points,incident=wall,
                        normal_E=fixed,DR_natural=archived,LW=dr['direct_LW'])
    ay_wave = ay['cc_incident'][steps-12]
    delta = np.linalg.norm(current-ay_wave,axis=(0,1))
    scale = np.linalg.norm(ay_wave,axis=(0,1))
    matched = delta/(2e-6*scale+1e-10*np.sqrt(len(steps)*len(av['points'])))
    lw = av['incident_reference'][steps-12]
    same(dq['original_times'],steps*DT)
    record = {'P55DR_wall_57x9_pass':ratio<=1.,'P55DR_wall_max_abs':float(difference.max()),
              'P55DR_wall_max_mixed_tolerance_ratio':ratio,
              'P55AY_direct_27x91_six_components_parity_pass':bool(np.all(matched<=1.)),
              'P55AY_direct_27x91_mixed_tolerance_ratios_Ex_Ey_Ez_Bx_By_Bz':matched,
              'direct_LW_candidate':metrics(current,lw),'direct_LW_DQ_baseline':metrics(dq['incident'],lw),
              'scope':'original 27 points, 91 frames, same physical clock and no filtering'}
    dump(out/'PRE_LOCAL_COMPARISON.json',record)
    if ratio>1. or not np.all(matched<=1.):
        raise QualityError('Real-history half-step controls failed prior to any local FDTD advance')
