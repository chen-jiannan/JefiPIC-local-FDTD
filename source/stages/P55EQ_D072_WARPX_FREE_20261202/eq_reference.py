"""Authenticate the D072 references and collect the paired WarpX diagnostics."""

from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
import re

import numpy as np


EVIDENCE = Path(__file__).resolve().parent / 'evidence'
CASE_ID = 'P55BK_PAIRED_CLOUD_ALIGNED_PEC_CUBOID_V1:P55BO:D072'
CPU_EXE_SHA256 = '21f5015901d052872e7e6708258822bb51ef0c8e1400746b5071e61e655cdeb7'
GRID = (168, 168, 336)
STEPS = 1556
PML_CELLS = 28
DT = 4.0121525032218136e-13
PARTICLES_PER_SPECIES = 42168
FAR_POINT_M = (-0.02289189189189189, 0.01664864864864865, -0.072)
WINDOW_SHA256 = '3e0f5e7e86a689dfe85f8d3d600958fee411b37e761e81bd0076977a4929eea2'
PARTICLES_SHA256 = '4d15ba6cdf3eddff0b8f98dac700d1aa9a190f87e98cea0c5b455b76222bce89'
EB_KEY = 'warpx.eb_implicit_function'
GPU_LINE = re.compile(r'^CUDA initialized with\s+(\d+)\s+(?:device\(s\)|GPU\(s\)|devices?|GPUs?)\b', re.M)
EVIDENCE_HASHES = {
    'D072_WINDOW.npy': '4f6c9f1dcd8b4b4cdaaffef2ae07ad84ad2f01d74f729481103372bb36826397',
    'JEFI_FREE_OBSERVABLES.npz': '50f246b499e5e9a6205cb207cc79b179e43621e053d7dd871db0d387470afcb0',
    'JEFI_FREE_SEAL.json': '3616bed5dfbd32302ea39b9127cba69e965d5483b6cdc88ce2abb328a40713a5',
    'JEFI_PEC_OBSERVABLES.npz': '61fa21176fd6a4c93278771de048ca799c535624012cc51021121b958090e15d',
    'JEFI_PEC_SEAL.json': 'a0d8d0c06198ee64f7d9b5ca4d8b6289ef8cb8ded594e84bafcdd23c367ed5e9',
    'REFERENCE_ORIGINS.json': '6a03ea5dfa0757cf655fb7d6b6f9bcc3d83f69083dca67c19d1b6e995e612e27',
    'WARPX_PEC_INPUT.gz': '2d86c086d2904e087a7df48d28cf032d588908a4df51e129af7de04379bdc004',
    'WARPX_PEC_OBSERVABLES.npz': '65d4033a851f2297a7b7d2e7e36e0837d8e50eb994d2d2fe64f211949e49274e',
    'WARPX_PEC_SEAL.json': '87ea8f9d34081bc1e75dbd5cb5859fa28bdbc67e377e769c245bcbdfa3f45306',
}
FIELDS = ('fields_SI', 'momentum_kg_m_s', 'counts')
CHANNELS = {'E': slice(0, 3), 'B': slice(3, 6), **dict(zip(('Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz'), range(6)))}


def _sha(raw):
    return sha256(raw).hexdigest()


def parse_inputs(raw):
    """Parse the registered ParmParse assignments and join native line continuations."""
    text = raw.decode('ascii').replace('\\\r\n', ' ').replace('\\\n', ' ')
    params = {}
    for line in text.splitlines():
        code = line.split('#', 1)[0].strip()
        if not code:
            continue
        key, equals, value = code.partition('=')
        key = key.strip()
        if not equals or key in params:
            raise ValueError(f'Malformed or repeated WarpX assignment: {key}')
        params[key] = ' '.join(value.strip().strip('"').split())
    return params


def _read_arrays(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return dict(data)


def _validate_observables(data, steps, dt, points):
    wanted = {'fields_SI': (steps+1, len(points), 6), 'momentum_kg_m_s': (steps, 2, 3), 'counts': (steps+1, 2)}
    for name in FIELDS:
        if data[name].shape != wanted[name] or not np.isfinite(data[name]).all():
            raise ValueError(f'Bad D072 diagnostic shape or nonfinite samples: {name}')
    expected_steps = np.arange(steps+1)
    np.testing.assert_array_equal(data['steps'], expected_steps)
    np.testing.assert_allclose(data['field_t_s'], expected_steps*dt, rtol=0., atol=3e-24)
    np.testing.assert_allclose(data['momentum_t_s'], (expected_steps[1:]-.5)*dt, rtol=0., atol=3e-24)
    np.testing.assert_allclose(data['point_m'], points, rtol=0., atol=2e-15)
    np.testing.assert_array_equal(data['counts'], np.full((steps+1, 2), PARTICLES_PER_SPECIES))


def load_reference():
    payload = {name: (EVIDENCE/name).read_bytes() for name in EVIDENCE_HASHES}
    for name, expected in EVIDENCE_HASHES.items():
        if _sha(payload[name]) != expected:
            raise ValueError(f'Frozen D072 reference hash mismatch: {name}')
    input_bytes = gzip.decompress(payload['WARPX_PEC_INPUT.gz'])
    origins = json.loads(payload['REFERENCE_ORIGINS.json'])
    seal = json.loads(payload['WARPX_PEC_SEAL.json'])
    jefi_seals = {branch: json.loads(payload[f'JEFI_{branch}_SEAL.json']) for branch in ('PEC', 'FREE')}
    if (seal['status'] != 'COMPLETE' or seal['smoke_only'] or seal['case_id'] != CASE_ID
            or seal['initial_particle_sha256'] != PARTICLES_SHA256 or seal['grid'] != list(GRID)
            or seal['steps'] != STEPS or seal['dt_s'] != DT or seal['pml_cells'] != PML_CELLS
            or seal['executable_sha256'] != CPU_EXE_SHA256 or _sha(input_bytes) != seal['actual_input_sha256']
            or seal['observations_sha256'] != EVIDENCE_HASHES['WARPX_PEC_OBSERVABLES.npz']):
        raise ValueError('Archived WarpX PEC is not the original Windows half-clock reference')
    for branch, saved in jefi_seals.items():
        identity = saved['identity']
        if (saved['status'] != 'D072_CACHED_ONLINE_BRANCH_COMPLETE' or saved['branch'] != branch
                or saved['observations_sha256'] != EVIDENCE_HASHES[f'JEFI_{branch}_OBSERVABLES.npz']
                or not saved['precheck']['passed'] or identity['EC_case_id'] != CASE_ID
                or saved['continuity']['samples'] != 3112 or not saved['continuity']['exact_CIC_face_continuity_pass']):
            raise ValueError(f'Archived JefiPIC {branch} reference failed its contract')
    jp_seal, jf_seal = (jefi_seals[name] for name in ('PEC', 'FREE'))
    if (jp_seal['identity']['FREE_archived_observations_SHA256'] != jf_seal['observations_sha256']
            or jp_seal['nonzero_feedback_boris_steps'] != 731 or jf_seal['nonzero_feedback_boris_steps'] != 0):
        raise ValueError('Archived P55EK PEC and P55EJ FREE are not the verified pair')
    pec, jp, jf = (_read_arrays(payload[n]) for n in ('WARPX_PEC_OBSERVABLES.npz',
                    'JEFI_PEC_OBSERVABLES.npz', 'JEFI_FREE_OBSERVABLES.npz'))
    points = np.asarray([FAR_POINT_M])
    _validate_observables(pec, STEPS, DT, points)
    _validate_observables(jp, STEPS//2, 2*DT, points)
    _validate_observables(jf, STEPS//2, 2*DT, points)
    near = jp['near_point_m']
    for branch in (jp, jf):
        np.testing.assert_array_equal(branch['near_point_m'], near)
        np.testing.assert_array_equal(branch['near_t_s'], branch['field_t_s'][:-1])
        if branch['near_fields_SI'].shape != (STEPS//2, 3, 6) or not np.isfinite(branch['near_fields_SI']).all():
            raise ValueError('Archived JefiPIC near-field history is invalid')
    window = np.load(io.BytesIO(payload['D072_WINDOW.npy']), allow_pickle=False)
    if (window.shape != (164,) or not np.all(np.diff(window) > 0.)
            or _sha(window.astype('<f8',copy=False).tobytes()) != WINDOW_SHA256):
        raise ValueError('D072 far-field receive clock differs from the original window')
    return dict(input_bytes=input_bytes, pec=pec, jefi_pec=jp, jefi_free=jf, window_t_s=window,
                near_point_m=near, jefi_delta={key: jp[key]-jf[key] for key in
                      ('fields_SI', 'near_fields_SI', 'momentum_kg_m_s')},
                metadata=dict(case_id=CASE_ID, grid=list(GRID), dt_s=DT, steps=STEPS, pml_cells=PML_CELLS,
                              reference_archives=origins, WarpX_PEC_seal=seal,
                              Jefi_fine_interval_counts={k:v['continuity']['samples'] for k,v in jefi_seals.items()},
                              first_Jefi_feedback_step=jp_seal['first_nonzero_feedback_step_zero_based'],
                              far_window_sha256=WINDOW_SHA256, registered_archive_hashes=EVIDENCE_HASHES.copy()))


def _with_line(raw, key, replacement):
    pattern = rb'^'+re.escape(key.encode('ascii'))+rb'\s*= [^\r\n]*$'
    out, count = re.subn(pattern, (key+' = '+replacement).encode('ascii'), raw, flags=re.M)
    if count != 1:
        raise ValueError(f'Expected exactly one original registered assignment: {key}')
    return out


def write_input(path, ref, *, branch, steps=STEPS, near=False, arena_bytes=None):
    """Copy the frozen original input and make the registered branch changes."""
    if branch not in ('PEC', 'FREE') or not 1 <= steps <= STEPS:
        raise ValueError('Unknown D072 branch or step count')
    raw = ref['input_bytes']
    if branch == 'FREE':
        # Retain ECT with the all-regular EB by selecting a uniformly open implicit function.
        raw = _with_line(raw, EB_KEY, '"-1"')
    if steps != STEPS:
        raw = _with_line(raw, 'max_step', str(steps))
    if near:
        raw = _with_line(raw, 'warpx.reduced_diags_names', 'momentum number p0 p1 p2 p3')
        extra = []
        for index, point in enumerate(ref['near_point_m'], 1):
            prefix = f'p{index}.'
            extra.extend(f'{prefix}{key} = {value}' for key,value in
                         (('intervals',1), ('path','reduced/'), ('type','FieldProbe'), ('interp_order',1)))
            extra.extend(f'{prefix}{axis}_probe = {value:.17g}' for axis,value in zip('xyz',point))
        raw += ('\n'.join(extra)+'\n').encode('ascii')
    if arena_bytes is not None:
        if type(arena_bytes) is not int or arena_bytes < 1:
            raise ValueError('AMReX initial arena must be a positive byte count')
        raw += f'amrex.the_arena_init_size = {arena_bytes}\n'.encode('ascii')
    Path(path).write_bytes(raw)
    return _sha(raw)


def validate_used_inputs(path, input_path):
    """Check exact frozen user assignments in the runtime-used input receipt."""
    expected = parse_inputs(Path(input_path).read_bytes())
    actual = parse_inputs(Path(path).read_bytes())
    for key, value in expected.items():
        observed = actual.get(key)
        if observed == value:
            continue
        if value in ('0','1') and observed in ('false','true') and (value=='1')==(observed=='true'):
            continue
        if key == EB_KEY or key.endswith('_function(x,y,z,t)'):
            if observed is not None and ''.join(observed.split()) == ''.join(value.split()):
                continue
        try:
            want = np.asarray(value.split(), dtype=float)
            got = np.asarray(observed.split(), dtype=float) if observed is not None else np.empty(0)
        except ValueError:
            want, got = None, None
        if want is None or not np.array_equal(want, got):
            raise ValueError(f'Effective WarpX assignment differs from generated input: {key}')
    count = sum(key.startswith(('ions.multiple_particles_','electrons.multiple_particles_')) for key in expected)
    if count != 14:
        raise ValueError('Complete phase-space bank and weights are required for both species')
    relevant = ('algo.maxwell_solver', 'algo.current_deposition', 'algo.particle_pusher',
                'algo.field_gathering', 'algo.particle_shape', 'warpx.const_dt', 'warpx.pml_ncell',
                'amr.n_cell', 'amr.blocking_factor', 'max_step', EB_KEY, 'warpx.reduced_diags_names')
    return dict(checked_assignments=len(expected), checked_particle_arrays=count,
                registered={key:actual[key] for key in relevant},
                used_input_sha256=_sha(Path(path).read_bytes()))


def validate_native_log(log, *, backend, steps):
    """Require the full numerical setup, step sequence and normal finalize."""
    required = (r'^Precision:\s*\|\s*DOUBLE\b', r'^Particle precision:\s*\|\s*DOUBLE\b',
                r'^Maxwell Solver:\s*\|\s*ECT\b', r'^Current Deposition:\s*\|\s*Esirkepov\b',
                r'^Particle Pusher:\s*\|\s*Boris\b', r'^Field Gathering:\s*\|\s*energy-conserving\b')
    if not all(re.search(pattern, log, re.M) for pattern in required) or 'AMReX' not in log or 'finalized' not in log:
        raise ValueError('WarpX log does not confirm the expected ECT double-precision run')
    ranks = re.findall(r'^MPI initialized with\s+(\d+)\s+MPI process(?:es)?\b', log, re.M)
    gpus = GPU_LINE.findall(log)
    if (backend not in ('cpu', 'cuda') or (ranks and ranks != ['1'])
            or (backend == 'cpu' and (gpus or '7 OMP threads' not in log))
            or (backend == 'cuda' and gpus != ['1'])):
        raise ValueError('WarpX native backend, thread or visible GPU count differs')
    version = re.search(r'^WarpX \(([^)]+)\)', log, re.M)
    if version is None or (backend == 'cpu' and version[1] != '26.11-dirty'):
        raise ValueError('Native WarpX version differs from the registered backend')
    grid_log = re.search(r'^[ \t]*Level\s+0\s+(\d+)\s+grids?\s+(\d+)\s+cells\s+(\S+)\s+% of domain', log, re.M)
    level = re.search(r'^Level 0: dt = ([^\s;]+)\s*; dx = ([^\s;]+)\s*; dy = ([^\s;]+)\s*; dz = ([^\s;]+)', log, re.M)
    if grid_log is None or level is None or int(grid_log[2]) != np.prod(GRID) or float(grid_log[3]) != 100.:
        raise ValueError('Native log lacks the full original D072 mesh and clock')
    np.testing.assert_allclose(np.asarray(level.groups(),dtype=float), [DT]+[.08/168]*3, rtol=1e-8, atol=0.)
    sequence = [int(s) for s in re.findall(r'^STEP (\d+) ends\.', log, re.M)]
    if sequence != list(range(1,steps+1)):
        raise ValueError('Native WarpX did not finish every intended D072 step')
    wall = re.findall(r'^Evolve time =\s*([0-9.eE+\-]+)\s+s;', log, re.M)
    return dict(version=version[1], native_boxes=int(grid_log[1]), native_cells=int(grid_log[2]),
                native_CUDA_count=int(gpus[0]) if gpus else 0, completed_steps=len(sequence),
                native_evolve_seconds=float(wall[-1]) if wall else None)


def collect(folder, *, steps, points, out_name='OBSERVABLES.npz'):
    """Collect native diagnostics on their original integer and momentum half-step clocks."""
    folder = Path(folder)
    nn = np.arange(steps+1)
    clock = nn*DT
    point_m = np.asarray(points,dtype=float)

    def read_table(name, columns):
        table = np.loadtxt(folder/'reduced'/f'{name}.txt', skiprows=1, ndmin=2)
        if table.shape != (len(nn),columns) or not np.isfinite(table).all():
            raise ValueError(f'Incomplete or nonfinite native WarpX diagnostic: {name}')
        np.testing.assert_array_equal(table[:,0], nn)
        np.testing.assert_allclose(table[:,1], clock, rtol=5e-13, atol=1e-24)
        return table

    momentum = read_table('momentum',20)
    number = read_table('number',8)
    arrays = []
    for index, point in enumerate(point_m):
        probe = read_table(f'p{index}',12)
        np.testing.assert_allclose(probe[:,2:5], np.broadcast_to(point,(len(nn),3)), rtol=0., atol=2e-14)
        arrays.append(probe[:,5:11])
    cfg = parse_inputs((folder/'inputs').read_bytes())
    first_weight = float(cfg['electrons.multiple_particles_weight'].split()[0])
    np.testing.assert_allclose(number[:,6:8], PARTICLES_PER_SPECIES*first_weight, rtol=1e-10, atol=0.)
    result = dict(steps=nn, field_t_s=clock, momentum_t_s=(nn[1:]-.5)*DT, point_m=point_m,
                  fields_SI=np.stack(arrays,axis=1), counts=number[:,3:5].astype(np.int64),
                  momentum_kg_m_s=np.stack((momentum[1:,5:8], momentum[1:,8:11]), axis=1))
    np.testing.assert_array_equal(number[:,3:5], result['counts'])
    _validate_observables(result,steps,DT,point_m)
    np.savez_compressed(folder/out_name, **result)
    return result


def _interpolate(clock, values, target):
    if target[0] < clock[0] or target[-1] > clock[-1] or not np.all(np.diff(clock)>0.):
        raise ValueError('D072 paired comparison would extrapolate outside sampled times')
    flat = values.reshape(len(clock),-1)
    return np.stack([np.interp(target,clock,col) for col in flat.T],axis=1).reshape((len(target),)+values.shape[1:])


def _metric(jefi, warp):
    delta = jefi-warp
    w = float(np.linalg.norm(warp))
    error = float(np.linalg.norm(delta))
    return dict(relative_L2=error/w if w else None, absolute_L2=error,
                reference_L2=w, JefiPIC_L2=float(np.linalg.norm(jefi)),
                absolute_RMS=float(np.sqrt(np.mean(delta**2))), max_abs=float(np.max(np.abs(delta))),
                WarpX_peak_abs=float(np.max(np.abs(warp))), JefiPIC_peak_abs=float(np.max(np.abs(jefi))))


def comparison(ref, pec, free):
    """Subtract paired self-consistent states and compare on common physical clocks."""
    points = np.asarray(pec['point_m'])
    if len(points) not in (1,4):
        raise ValueError('Expected one far probe or the three additional registered near probes')
    expected_points = (np.asarray([FAR_POINT_M]) if len(points)==1
                       else np.concatenate((np.asarray([FAR_POINT_M]),ref['near_point_m'])))
    for data in (pec,free):
        _validate_observables(data,STEPS,DT,expected_points)
    jp, jf = ref['jefi_pec'], ref['jefi_free']
    td = ref['window_t_s']
    wf = _interpolate(pec['field_t_s'], (pec['fields_SI']-free['fields_SI'])[:,:1],td)
    jef = _interpolate(jp['field_t_s'], jp['fields_SI']-jf['fields_SI'],td)
    wm = pec['momentum_kg_m_s']-free['momentum_kg_m_s']
    tm = jp['momentum_t_s']
    close = ref['metadata']['first_Jefi_feedback_step']
    aligned_momentum = _interpolate(pec['momentum_t_s'],wm,tm)
    jm = jp['momentum_kg_m_s']-jf['momentum_kg_m_s']

    def channels(j, w):
        return {key:_metric(j[...,column],w[...,column]) for key,column in CHANNELS.items()}

    metrics = dict(far_PEC_minus_FREE=channels(jef,wf),
                   far_PEC_total=channels(_interpolate(jp['field_t_s'],jp['fields_SI'],td),
                                          _interpolate(pec['field_t_s'],pec['fields_SI'][:,:1],td)),
                   far_FREE_total=channels(_interpolate(jf['field_t_s'],jf['fields_SI'],td),
                                           _interpolate(free['field_t_s'],free['fields_SI'][:,:1],td)),
                   post_feedback_momentum={name: {**{axis:_metric(jm[close:,i,k],aligned_momentum[close:,i,k])
                                 for k,axis in enumerate('xyz')},
                                 'vector':_metric(jm[close:,i],aligned_momentum[close:,i]),
                                 'final_JefiPIC_kg_m_s':jm[-1,i].tolist(),
                                 'final_aligned_WarpX_kg_m_s':aligned_momentum[-1,i].tolist()}
                        for i,name in enumerate(('electron','ion'))},
                   pre_feedback_peak_abs_momentum_kg_m_s=dict(JefiPIC=float(np.max(np.abs(jm[:close]))),
                                    WarpX=float(np.max(np.abs(aligned_momentum[:close])))),
                   original_far_samples=len(td), momentum_samples=len(tm),
                   first_feedback_step_zero_based=close, first_feedback_momentum_clock_s=float(tm[close]),
                   comparison_clock='Original integer-state field clock and velocity half-step momentum clock',
                   magnetic_reference_diagnostic_only=True)
    samples = dict(far_t_s=td, far_point_m=points[:1], JefiPIC_far_delta_SI=jef, WarpX_far_delta_SI=wf,
                   momentum_t_s=tm, JefiPIC_momentum_delta_kg_m_s=jm, WarpX_momentum_delta_kg_m_s=aligned_momentum)
    if len(points)==4:
        tn = jp['near_t_s']
        wn = _interpolate(pec['field_t_s'], (pec['fields_SI']-free['fields_SI'])[:,1:],tn)
        jn = jp['near_fields_SI']-jf['near_fields_SI']
        metrics['near_PEC_minus_FREE'] = {f'probe_{i+1}':channels(jn[:,i],wn[:,i]) for i in range(3)}
        samples.update(near_t_s=tn, near_point_m=points[1:], JefiPIC_near_delta_SI=jn,WarpX_near_delta_SI=wn)
    else:
        metrics['near_PEC_minus_FREE_scope'] = 'NOT_MEASURED_WITH_ARCHIVED_SINGLE_PROBE_CPU_PEC'
    return metrics, samples
