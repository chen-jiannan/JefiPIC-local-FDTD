"""Pinned A and DY observations and a single original V032 source reconstruction."""

import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DS = HERE.parent/'P55DS_B2_NATURAL_CLOCK_20261127'
sys.path.insert(0,str(DS))
import kit


CASE = 'P55DZ_REAL_CLOUD_A_V032_NATURAL_CLOCK_ALL_NATIVE_FACES'
OUT = kit.RESULTS/'p55dz_a_face_quadrature'
EVIDENCE = HERE/'evidence'
N_SOURCE = 625
TICKS = np.arange(48,624,2)
CHECK_FRAMES = (0,48,98,150,200,246,278,287)


def verify_inputs():
    kit.verify_package(HERE)
    parents = kit.read(HERE/'PARENTS.json')
    for key,path in (('DS',DS),('AY',kit.AY)):
        kit.verify_package(path,parents[key+'_manifest_SHA256'])
    cfg = kit.read(kit.AY/'CONTRACT.json')
    for name,digest in cfg['locked_files'].items():
        kit.verify(Path(name),digest)
    obs = kit.arrays(EVIDENCE/'A_REFERENCE.npz')
    p = cfg['physics']
    if (p['dt']!=kit.FINE_DT or p['source_slots']!=N_SOURCE or p['history_len']!=640
            or p['source_h']!=.004 or tuple(p['crop_shape'])!=(74,143,123)):
        raise kit.EvidenceError('Original A source registration differs')
    for name,shape in (('points',(76,3)),('times',(288,)),('release_times',(288,)),
        ('LW',(288,76,6)),('P55AA_NATIVE_MIDPOINT',(288,76,6)),('P55DY_incident',(91,27,6)),
        ('P55DY_times',(91,)),('P55DY_points',(27,3))):
        if obs[name].shape!=shape or not np.isfinite(obs[name]).all():
            raise kit.EvidenceError(f'Incomplete A or DY archive {name}')
    np.testing.assert_array_equal(obs['times'],TICKS*p['dt'])
    frames, points = obs['overlap_time_index'], obs['overlap_points_index']
    np.testing.assert_array_equal(frames,np.arange(98,279,2))
    np.testing.assert_array_equal(points,np.arange(27))
    kit.same(obs['times'][frames],obs['P55DY_times'])
    kit.same(obs['points'][points],obs['P55DY_points'])
    for key, target in (('E',.03517406276241579),('B',.0627410851212093)):
        np.testing.assert_allclose(kit.metrics(obs['P55AA_NATIVE_MIDPOINT'],obs['LW'])[key]['relative_L2'],
                                   target,rtol=0.,atol=2e-13)
    nx,ny,nz = p['crop_shape']
    raw_gib = 8*p['history_len']*(4*nx*ny*nz+ny*nz+nx*nz+nx*ny)/2**30
    return cfg,obs,parents,raw_gib+16.


def endpoint(cp, hist, shape, tick, h, dt):
    """Same all-cell density-endpoint check as P55AA on the retained native crop."""
    nx,ny,nz = shape
    r0, r1 = hist[0][tick-1].reshape(shape), hist[0][tick].reshape(shape)
    jx = hist[1][tick].reshape(nx+1,ny,nz)
    jy = hist[2][tick].reshape(nx,ny+1,nz)
    jz = hist[3][tick].reshape(nx,ny,nz+1)
    div = ((jx[1:]-jx[:-1])+(jy[:,1:]-jy[:,:-1])+(jz[:,:,1:]-jz[:,:,:-1]))/h
    delta = r1-r0
    defect = delta+dt*div
    peak, norm, density_peak, density_norm, dr, dj = (
        float(x.get()) for x in (cp.max(cp.abs(defect)),cp.linalg.norm(defect),
        cp.max(cp.abs(r1)),cp.linalg.norm(r1),cp.linalg.norm(delta/dt),cp.linalg.norm(div)))
    relative = (norm/dt)/(dr+dj+1e-30)
    mixed = (peak<=1e-10*density_peak+1e-8 and norm<=1e-10*density_norm+1e-8*np.sqrt(r1.size))
    if not np.isfinite(relative) or not mixed:
        raise kit.QualityError(f'Original A endpoint mixed guard failed at source slot {tick}')
    return {'slot':tick,'max_abs':peak,'defect_L2':norm,'relative_subtraction':relative,'mixed_pass':bool(mixed)}


def same_receipts(path, records, charges):
    import hashlib

    q_sig = hashlib.sha256(np.ascontiguousarray(charges,dtype=np.float64).tobytes()).hexdigest()
    if q_sig!=records['all_charges_SHA256']:
        raise kit.EvidenceError('Full charge fingerprint differs from P55AA')
    keys = ('slot','position_SHA256','velocity_SHA256','particles_per_species')
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows)!=N_SOURCE or len(records['rows'])!=N_SOURCE:
        raise kit.QualityError('Incomplete real particle trajectory receipts')
    for i,(a,b) in enumerate(zip(rows,records['rows'])):
        if a['slot']!=i or {key:a[key] for key in keys}!=b or not a['fixed_global_exterior_exact_zero']:
            raise kit.EvidenceError(f'Original A/DY trajectory or crop exterior mismatch at source slot {i}')


def parity(candidate, reference):
    err = np.abs(candidate-reference)
    ratio = err/(1e-10+2e-6*np.abs(reference))
    dims = tuple(range(err.ndim-1))
    return {'max_abs':np.max(err,axis=dims),'max_mixed_ratio':np.max(ratio,axis=dims),
            'pass':bool(np.isfinite(ratio).all() and np.all(ratio<=1.))}
