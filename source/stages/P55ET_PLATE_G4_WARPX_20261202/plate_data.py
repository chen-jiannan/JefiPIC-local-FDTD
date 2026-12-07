"""Read the original P55DK inputs and compare matched plate PEC/FREE increments."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DK = HERE.with_name('P55DK_PLATE_CA_DI_20261125')
DK_MANIFEST = '7036aebe39ecf0ad2c0317a07cf069369b65bafe37225e6be79245c9cef919b6'
STEPS = 778
WARP_STEPS = 2 * STEPS
CHANNELS = {'E': slice(0,3), 'B': slice(3,6), **dict(zip(('Ex','Ey','Ez','Bx','By','Bz'),range(6)))}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_package(root, expected=None):
    path = root/'MANIFEST.json'
    actual = digest(path)
    if expected is not None and actual != expected:
        raise ValueError(f'Unexpected package manifest SHA256: {path}')
    for name, entry in json.loads(path.read_bytes())['files'].items():
        target = (root/name).resolve()
        expected_item = entry['sha256'] if isinstance(entry,dict) else entry
        if root.resolve() not in target.parents or digest(target) != expected_item:
            raise ValueError(f'Input SHA256 mismatch: {target}')
    return actual


def load_plate(root=DK):
    pin = verify_package(root, DK_MANIFEST)
    p = root/'case'
    cfg = json.loads((p/'CASE.json').read_bytes())
    cfg['case_sha256'] = digest(p/'CASE.json')
    positions_path = p/'particles.npz'
    if digest(positions_path) != cfg['particle_sha256']:
        raise ValueError('P55DK particle source hash differs')
    with np.load(positions_path, allow_pickle=False) as raw:
        initial, velocities, weights = [raw[n] for n in ('positions_m','velocities_m_s','weight')]
    count = cfg['particles_per_species']
    if (cfg['case_id'] != 'P55DK_PEC_PLATE_BIMODAL_TOPHAT_V1:D072' or count != 42168
            or cfg['steps'] != STEPS or cfg['timefactor'] != 4 or initial.shape != (count,3)
            or initial.dtype != np.float64 or not np.isfinite(initial).all()
            or velocities.shape != initial.shape or np.any(velocities != 0.)
            or weights.shape != (count,) or np.any(weights != cfg['macro_weight'])):
        raise ValueError('Invalid P55DK particle population or clock')
    times_path = p/'PROBE_TIMES.npy'
    times = np.load(times_path, allow_pickle=False)
    if (times.shape != (164,) or times.dtype != np.float64
            or not np.allclose(np.diff(times),cfg['dt_s'],atol=5e-21,rtol=0.)
            or not 0. < times[0] < times[-1] <= STEPS*cfg['dt_s']):
        raise ValueError('The original P55DK observation window is invalid')
    from plate_geom import PLATE_NEAR_M

    near = np.asarray(PLATE_NEAR_M,dtype=np.float64)
    lo, hi = np.asarray(cfg['domain_m'])
    box_lo, box_hi = np.asarray(cfg['box_m'])
    h = (hi-lo)/np.asarray(cfg['warpx_grids'][0])
    np.testing.assert_allclose((np.asarray(cfg['box_m'])-lo)/h,
                               np.rint((np.asarray(cfg['box_m'])-lo)/h),rtol=0.,atol=1e-10)
    if (near.shape != (3,3) or not np.isfinite(near).all() or np.any(near <= lo+8*h)
            or np.any(near >= hi-8*h) or np.any(np.all((near >= box_lo)&(near <= box_hi),axis=1))):
        raise ValueError('New near probes must sample vacuum away from the outer boundary')
    meta = dict(DK_manifest_sha256=pin, particles_sha256=cfg['particle_sha256'], case_sha256=cfg['case_sha256'],
                original_probe_times_sha256=digest(times_path), initialization=json.loads((p/'INITIALIZATION.json').read_bytes()))
    return cfg,initial,times,near,meta


def _interp(clock, values, times):
    if (not np.isfinite(values).all() or len(clock)!=len(values) or not np.all(np.diff(clock)>0.)
            or times[0] < clock[0] or times[-1] > clock[-1]):
        raise ValueError('Plate comparison would extrapolate or has nonfinite values')
    cols = values.reshape(len(clock),-1)
    return np.stack([np.interp(times,clock,c) for c in cols.T],axis=1).reshape((len(times),)+values.shape[1:])


def _metrics(values, reference):
    diff = values-reference
    norm = float(np.linalg.norm(reference))
    size = float(np.linalg.norm(diff))
    return dict(relative_L2=size/norm if norm else None, absolute_RMS=float(np.sqrt(np.mean(diff*diff))),
                reference_RMS=float(np.sqrt(np.mean(reference*reference))),
                maximum_absolute=float(np.max(np.abs(diff))), reference_peak=float(np.max(np.abs(reference))))


def _components(jefi, warpx):
    return {k:_metrics(jefi[...,c],warpx[...,c]) for k,c in CHANNELS.items()}


def validate_observations(cfg, near, data, engine):
    steps = STEPS if engine == 'G4' else WARP_STEPS
    dt = cfg['dt_s'] if engine == 'G4' else cfg['dt_s']/2
    expected = (np.asarray(cfg['probes_m']) if engine=='G4' else np.concatenate((cfg['probes_m'],near)))
    arrays = {'fields_SI':(steps+1,len(expected),6),'momentum_kg_m_s':(steps,2,3),'counts':(steps+1,2)}
    if engine == 'G4':
        arrays['near_fields_SI'] = (steps,3,6)
        np.testing.assert_allclose(data['near_point_m'],near,rtol=0.,atol=2e-15)
        np.testing.assert_allclose(data['near_t_s'],np.arange(steps)*dt,rtol=0.,atol=3e-24)
    for key, shape in arrays.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f'Bad {engine} shape or values: {key}')
    np.testing.assert_allclose(data['point_m'],expected,rtol=0.,atol=2e-15)
    np.testing.assert_array_equal(data['counts'],np.full((steps+1,2),cfg['particles_per_species']))
    np.testing.assert_allclose(data['field_t_s'],np.arange(steps+1)*dt,rtol=0.,atol=3e-24)
    np.testing.assert_allclose(data['momentum_t_s'],(np.arange(steps)+.5)*dt,rtol=0.,atol=3e-24)


def compare_plate(cfg, times, near, obs, receipts):
    for engine, branches in obs.items():
        for branch, data in branches.items():
            validate_observations(cfg,near,data,engine)
    jp,jf = (obs['G4'][branch] for branch in ('PEC','FREE'))
    wp,wf = (obs['WARPX'][branch] for branch in ('PEC','FREE'))
    first = receipts['G4']['PEC']['method']['first_nonzero_feedback_step_zero_based']
    if first is None or not 0<first<STEPS or receipts['G4']['FREE']['method']['nonzero_feedback_boris_steps'] != 0:
        raise ValueError('The plate case did not retain a meaningful feedback comparison')
    jpec = _interp(jp['field_t_s'],jp['fields_SI'],times)
    wpec = _interp(wp['field_t_s'],wp['fields_SI'][:,:1],times)
    jfree = _interp(jf['field_t_s'],jf['fields_SI'],times)
    wfree = _interp(wf['field_t_s'],wf['fields_SI'][:,:1],times)
    jd,wd = jpec-jfree,wpec-wfree
    total, free, far_delta = _components(jpec,wpec),_components(jfree,wfree),_components(jd,wd)
    tn = jp['near_t_s']
    jn = jp['near_fields_SI']-jf['near_fields_SI']
    wn = _interp(wp['field_t_s'],(wp['fields_SI']-wf['fields_SI'])[:,1:],tn)
    tm = jp['momentum_t_s']
    jm = jp['momentum_kg_m_s']-jf['momentum_kg_m_s']
    wm = _interp(wp['momentum_t_s'],wp['momentum_kg_m_s']-wf['momentum_kg_m_s'],tm)
    momentum = {name: {'vector':_metrics(jm[first:,i],wm[first:,i]),
                        **{axis:_metrics(jm[first:,i,k],wm[first:,i,k]) for k,axis in enumerate('xyz')}}
                for i,name in enumerate(('electron','ion'))}
    e, ez = (total[k]['relative_L2'] for k in ('E','Ez'))
    report = dict(status='P55ET_PLATE_INDEPENDENT_COMPARISON_MEASURED', original_DK_far_samples=len(times),
                  original_DK_far_time_window_s=times[[0,-1]], near_points_m=near,
                  far_PEC_total=total, far_FREE_total=free, far_PEC_minus_FREE=far_delta,
                  far_PEC_total_E_and_Ez_below_5_percent=(e is not None and ez is not None and e < .05 and ez < .05),
                  near_PEC_minus_FREE={f'probe_{i+1}':_components(jn[:,i],wn[:,i]) for i in range(len(near))},
                  post_feedback_momentum=momentum, first_G4_feedback_step_zero_based=first,
                  first_G4_feedback_momentum_time_s=tm[first],
                  pre_feedback_peak_abs_momentum_kg_m_s=dict(G4=float(np.max(np.abs(jm[:first]))),
                                                              WarpX=float(np.max(np.abs(wm[:first])))),
                  B_is_diagnostic=True, case_id=cfg['case_id'])
    arrays = dict(far_t_s=times, far_point_m=cfg['probes_m'], G4_PEC_total_SI=jpec,WarpX_PEC_total_SI=wpec,
                  G4_FREE_total_SI=jfree,WarpX_FREE_total_SI=wfree,G4_far_delta_SI=jd,WarpX_far_delta_SI=wd,
                  near_t_s=tn,near_point_m=near,G4_near_delta_SI=jn,WarpX_near_delta_SI=wn,
                  momentum_t_s=tm,G4_momentum_delta_kg_m_s=jm,WarpX_momentum_delta_kg_m_s=wm)
    return report,arrays
