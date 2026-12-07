"""Case identity, read-only evidence and reporting for the one new B2 branch."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("JEFIPIC_DATA_GENERATION", "data_generation")).expanduser().resolve()
V = BASE / 'V036_farfield_distance_observation_scaling_V2'
SOURCE = V / 'P54_V9_REVIEW_20261021'
RESULTS = V / 'V036_P54_25K_ONLINE_PILOT'
OUT = RESULTS / 'p55ds_b2_natural_clock'
AY = SOURCE / 'P55AY_REALCLOUD_B2_V032_20261118'
BD = SOURCE / 'P55BD_ALIGNED_ECHO_20261118'
ROOT = BASE / 'JefiPIC-charge_conservation'
BENCH = BASE / 'JefiPIC_Benchmark_A_Gate3_A0v004_refinedPEC_v008'
RUNTIME = BENCH / 'v023_runtime'
HOST = RUNTIME / 'vendor/local_fdtd'
CASE_ID = 'P55DS_B2_CLOUD_V032_NATURAL_HALF_H004_SINGLE_CLOSED_YEE'
RESULT_ZIP = 'P55DS_B2_NATURAL_CLOCK_RESULTS.zip'
DT = .002309401076758503
FINE_DT = DT / 4
LOCAL_DT = DT / 2
LOCAL_H = .004
N_LOCAL = 218
N_SURFACE = 217
N_SOURCE = 625
N_FACE = 169510
GROUPS = ('D010', 'D012', 'D014')
OFFSETS = (0, 8, 17)
LABELS = ('Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz')


class EvidenceError(RuntimeError):
    pass


class QualityError(RuntimeError):
    pass


class ResourceError(RuntimeError):
    pass


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, data):
    def encode(value):
        if isinstance(value,np.generic):
            return value.item()
        if isinstance(value,np.ndarray):
            return value.tolist()
        if isinstance(value,Path):
            return str(value)
        raise TypeError(type(value).__name__)

    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=encode)+'\n',encoding='utf-8')
    tmp.replace(path)


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def verify(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise EvidenceError(f'Missing or changed SHA256 for {path}')


def verify_package(path, manifest_digest=None):
    manifest = path / 'MANIFEST.json'
    if manifest_digest is not None:
        verify(manifest, manifest_digest)
    for name, info in read(manifest)['files'].items():
        member = (path / name).resolve()
        if path.resolve() not in member.parents:
            raise EvidenceError(f'Manifest path escapes {path}: {name}')
        verify(member, info['sha256'])


def verify_inputs():
    verify_package(HERE)
    pinned = read(HERE / 'PARENTS.json')
    for name, folder in (('AY', AY), ('BD', BD)):
        verify_package(folder, pinned[name])
    ay, bd = (read(folder/'CONTRACT.json') for folder in (AY, BD))
    locked = dict(ay['locked_files'])
    for name, digest in bd['locked_files'].items():
        if name in locked and locked[name] != digest:
            raise EvidenceError(f'Conflicting parent source hash: {name}')
        locked[name] = digest
    for name, digest in locked.items():
        verify(Path(name), digest)
    return ay, bd, locked


def parent_module_path(path):
    sys.path[:0] = list(map(str,(path,ROOT,RUNTIME,HOST,BENCH)))


def experiment_key(reference_hashes):
    identity={'delivery':sha(HERE/'MANIFEST.json'),'reference_sha256':reference_hashes}
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode('utf-8')).hexdigest()


def parent_outputs():
    pinned = read(HERE/'PARENTS.json')
    ay_out = RESULTS/'p55ay_realcloud_B2_v032'/'experiments'/pinned['AY_identity'][:20]
    bd_out = RESULTS/'p55bd_aligned_echo'/'experiments'/pinned['BD'][:20]
    return ay_out, bd_out


def recorded(out, name):
    catalog = out / 'RESULT_CATALOG.json'
    if not catalog.is_file():
        raise EvidenceError(f'Existing experiment catalog missing: {catalog}')
    record = read(catalog).get(name)
    if isinstance(record, dict):
        record = record.get('SHA256', record.get('sha256'))
    path = out / name
    verify(path, record)
    return path


def residual(candidate, reference):
    if candidate.shape != reference.shape or not (np.isfinite(candidate).all() and np.isfinite(reference).all()):
        raise QualityError('Invalid finite common-clock fields')
    difference = candidate - reference
    scale = float(np.linalg.norm(reference))
    error = float(np.linalg.norm(difference))
    return {'relative_L2': error/scale if scale else None, 'difference_L2': error,
            'reference_L2': scale, 'max_abs': float(np.max(np.abs(difference)))}


def metrics(candidate, reference):
    result = {}
    for label, channel in [('E', slice(0, 3)), ('B', slice(3, 6)), *zip(LABELS, range(6))]:
        result[label] = residual(candidate[..., channel], reference[..., channel])
    return result


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-14)


def requested_frames(evaluate, av, aligned, steps):
    original = np.asarray([evaluate(av['points'], int(step)) for step in steps])
    group_frames = []
    for group, shift in enumerate(OFFSETS):
        ids = aligned['original_observer_indices'][group]
        points = aligned['points'][group]
        group_frames.append(np.asarray([original[step-steps[0],ids] if step<=steps[-1]
                                       else evaluate(points,int(step)) for step in steps+shift]))
    return original, np.stack(group_frames)


def references():
    ay_out, bd_out = parent_outputs()
    av_path = AY/'evidence'/'AV_QV_AND_REFERENCE.npz'
    ay_path = recorded(ay_out, 'MATCHED_CC_QV_REFERENCE.npz')
    bd_path = recorded(bd_out, 'ALIGNED_SCATTER_AND_LW.npz')
    bc_path = BD/'evidence'/'BC_MATCHED_SCATTERED.npz'
    av, ay, bd, bc = map(arrays, (av_path, ay_path, bd_path, bc_path))
    p = av['points']
    steps = np.arange(61, 152)
    observed = np.rint(av['times']/DT).astype(int)
    if (p.shape != (27, 3) or not np.array_equal(observed, np.arange(12, 156))
            or bd['groups'].tolist() != list(GROUPS)):
        raise EvidenceError('Original observer or output clock registration differs')
    same(av['times'], observed*DT)
    same(bc['times'], steps*DT)
    for key in ('points', 'times', 'incident_reference', 'scattered_reference'):
        np.testing.assert_array_equal(av[key], ay[key])
    np.testing.assert_array_equal(p, bc['points'])
    np.testing.assert_array_equal(av['scattered_reference'][steps-12], bc['LW'])
    np.testing.assert_array_equal(av['scattered'][steps-12], bc['AV_ORIGINAL_REUSED'])
    for group, shift in enumerate(OFFSETS):
        ids = bd['original_observer_indices'][group]
        gticks = steps + shift
        same(bd['points'][group], p[ids])
        same(.71 - p[ids, 0], (10 + 2*group)/100)
        same(bd['times'][group], gticks*DT)
        within_av = gticks <= 155
        within_bc = gticks <= 151
        np.testing.assert_array_equal(bd['LW'][group, within_av],
                                      av['scattered_reference'][gticks[within_av]-12][:, ids])
        np.testing.assert_array_equal(bd['BB_H004'][group, within_bc],
                                      bc['BB_H004'][gticks[within_bc]-61][:, ids])
    all_ids = bd['original_observer_indices'].reshape(-1)
    np.testing.assert_array_equal(np.sort(all_ids), np.arange(27))
    for a, shape in ((av['incident_reference'], (144, 27, 6)), (ay['cc_incident'], (144, 27, 6)),
                     (ay['cc_scattered'], (144, 27, 6)), (bd['LW'], (3, 91, 9, 6)),
                     (bd['BB_H004'], (3, 91, 9, 6))):
        if a.shape != shape or not np.isfinite(a).all():
            raise EvidenceError('Incomplete retained reference/baseline shape')
    # Recompute the retained coarse measurements to catch a wrong AY result variant.
    aval = metrics(ay['cc_scattered'][steps-12], bc['LW'])
    ay_report_path = recorded(ay_out, 'B2_V032_COMPARISON.json')
    ay_report = read(ay_report_path)
    for k in ('E','B'):
        np.testing.assert_allclose(aval[k]['relative_L2'],
                                   ay_report['primary']['scattered_'+k]['V032_relative_L2'], rtol=0, atol=2e-13)
    dq, surface, dr = anchors()
    for actual, expected in ((dq['original_steps'],steps),(dq['original_times'],steps*DT),
            (dq['points'],p),(dq['aligned_times'],bd['times']),(dq['aligned_points'],bd['points']),
            (dq['LW_direct_original'],av['incident_reference'][steps-12]),(dq['LW_scattered_original'],bc['LW']),
            (dq['LW_scattered_aligned'],bd['LW']),(surface['points'],av['patch_points']),
            (surface['times'][::2],av['surface_times'][:109]),(dr['points'],av['patch_points'])):
        same(actual,expected)
    early = np.arange(52,109)
    np.testing.assert_array_equal(dr['source_time_ticks'],4*early)
    same(dr['times'],av['surface_times'][early])
    np.testing.assert_array_equal(dr['direct_LW'],-av['surface_incident_reference'][early,:,0])
    np.testing.assert_array_equal(dr['v61_archive'],-surface['incident'][early*2,:,0])
    for spectra,key,shape in ((dq,'incident',(91,27,6)),(dq,'scattered',(91,27,6)),
            (dq,'aligned_incident',(3,91,9,6)),(dq,'aligned_scattered',(3,91,9,6)),
            (surface,'sigmaK',(217,9,4)),(surface,'flux',(217,6)),(dr,'field_normal',(2,57,9))):
        if spectra[key].shape!=shape or not np.isfinite(spectra[key]).all():
            raise EvidenceError(f'Invalid registered P55DQ/P55DR field {key}')
    source_paths = (av_path, ay_path, bd_path, bc_path, ay_report_path, *anchor_paths())
    return av, ay, bd, bc, steps, {str(path): sha(path) for path in source_paths}


def anchor_paths():
    return tuple(HERE/'evidence'/name for name in ('DQ_COMPARISON_WAVEFORMS.npz',
                 'DQ_CENTRAL_SURFACE.npz','DR_WALL_NORMAL_FIELDS.npz'))


def anchors():
    return tuple(arrays(path) for path in anchor_paths())


def gpu_resources(out, required):
    gpu_id = os.environ.get('GPU_ID', '')
    if not gpu_id.isdigit():
        raise ResourceError('Set GPU_ID to an explicit physical index')
    keys = ('index', 'name', 'uuid', 'pci.bus_id', 'memory.free', 'memory.total', 'driver_version')
    command = ['nvidia-smi', '-i', gpu_id, '--query-gpu=' + ','.join(keys), '--format=csv,noheader,nounits']
    values = subprocess.check_output(command, text=True, timeout=10).strip().split(',')
    if len(values) != len(keys):
        raise ResourceError('nvidia-smi did not return one GPU')
    gpu = dict(zip(keys, map(str.strip, values)))
    gpu['free_GiB'] = float(gpu['memory.free'])/1024
    stats = {'GPU':gpu, 'required_free_GiB':required, 'host_available_GiB':host_memory(),
             'disk_free_GiB':shutil.disk_usage(out).free/2**30, 'runtime_reserve_GiB':8}
    dump(out/'PREFLIGHT.json', stats)
    if gpu['free_GiB'] < required or stats['host_available_GiB'] < 64 or stats['disk_free_GiB'] < 2:
        raise ResourceError(f'GPU/host/disk below required resources. See {out / "PREFLIGHT.json"}')
    return gpu


def host_memory():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])/2**20
    raise ResourceError('Host memory telemetry unavailable')


def cu_context(out, gpu, required):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    os.environ['NUMBA_CACHE_DIR'] = str(out/'numba_cache')
    import cupy as cp
    import numba

    pci = str(cp.cuda.Device(0).pci_bus_id)
    if not pci.lower().endswith(gpu['pci.bus_id'].lower()[-7:]):
        raise ResourceError('Actual CUDA PCI identity differs from preflight GPU')
    free = cp.cuda.runtime.memGetInfo()[0]/2**30
    dump(out/'GPU_RUNTIME.json', {'GPU':gpu, 'CUDA_PCI':pci, 'free_after_context_GiB':free,
                                 'CuPy':cp.__version__, 'Numba':numba.__version__, 'numpy':np.__version__})
    if free < required:
        raise ResourceError('After CUDA initialization, free memory below phase requirement')
    cp.get_default_memory_pool().set_limit(size=int((free-8)*2**30))
    return cp


class Monitor:
    def __init__(self, cp):
        self.cp = cp
        self.minimum = float('inf')
        self.peak = 0.

    def __call__(self):
        free = self.cp.cuda.runtime.memGetInfo()[0]/2**30
        self.minimum = min(free, self.minimum)
        self.peak = max(self.peak, self.cp.get_default_memory_pool().total_bytes()/2**30)
        if free < 8 or host_memory() < 8:
            raise ResourceError('8 GiB runtime reserve reached')

    def report(self):
        return {'sampled_min_GPU_free_GiB':self.minimum if np.isfinite(self.minimum) else None,
                'sampled_peak_CuPy_reserved_GiB':self.peak, 'memory_sampling_is_not_hardware_peak':True}


def replay_slots():
    return 433


def phase_memory(ay, bd):
    nx, ny, nz = ay['physics']['crop_shape']
    n = nx*ny*nz
    incident = 8*ay['physics']['history_len']*(4*n + ny*nz + nx*nz + nx*ny)/2**30
    shape = bd['histories']['BB_H004']['source5_spec']['shape']
    scattered = 32*replay_slots()*int(np.prod(shape))/2**30
    return {'LOCAL':max(32., incident+16), 'SCATTER':max(32., scattered+16)}
