"""Strict report I/O and resource checks."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from report_json import dump

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("JEFIPIC_DATA_GENERATION", "data_generation")).expanduser().resolve()
V036 = BASE/'V036_farfield_distance_observation_scaling_V2'
STAGE = V036/'V036_P54_25K_ONLINE_PILOT/p55bg_b1_oblique'
GIB = 2**30
GPU_SCRATCH_GIB = 4.
GPU_RUNTIME_RESERVE_GIB = 4.
HOST_RUNTIME_RESERVE_GIB = 8.


class ResourceBlocked(RuntimeError):
    pass


class EvidenceConflict(RuntimeError):
    pass


class QualityFailure(RuntimeError):
    pass


def read(path):
    return Path(path).read_text(encoding='utf-8-sig')


def read_json(path):
    return json.loads(read(path))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def verify_hashes(files,root=None):
    actual = {}
    for name,expected in files.items():
        path = Path(name) if root is None else (root/name).resolve()
        if root is not None and root not in path.parents:
            raise EvidenceConflict('Delivery contains an out-of-package path: '+name)
        actual[name] = sha(path)
        if actual[name]!=expected:
            raise EvidenceConflict('Input SHA256 changed: '+str(path))
    return actual


def gpu_info():
    gpu_id = os.environ.get('GPU_ID','')
    if not gpu_id.isdigit():
        raise ValueError('Set explicit physical GPU_ID')
    columns = 'index,name,uuid,pci.bus_id,memory.free,memory.total,driver_version'
    info = subprocess.check_output(['nvidia-smi','-i',gpu_id,'--query-gpu='+columns,
                                    '--format=csv,noheader,nounits'],text=True,timeout=10)
    rows = list(csv.reader(io.StringIO(info)))
    if len(rows)!=1:
        raise ValueError('Expected one physical GPU record')
    gpu = dict(zip(columns.split(','),[v.strip() for v in rows[0]]))
    if int(gpu['index'])!=int(gpu_id):
        raise ValueError('Selected GPU index differs')
    gpu['free_GiB'] = float(gpu['memory.free'])/1024
    return gpu


def host_available():
    for line in Path('/proc/meminfo').read_text(encoding='ascii').splitlines():
        if line.startswith('MemAvailable:'):
            return float(line.split()[1])/1024**2
    raise RuntimeError('Cannot read MemAvailable')


def preflight(out,study):
    gpu = gpu_info()
    host,disk = host_available(),shutil.disk_usage(out).free/GIB
    checks = {'GPU':gpu['free_GiB']>=study['startup_GPU_free_GiB'],
              'host':host>=study['startup_host_available_GiB'],
              'disk':disk>=study['startup_disk_free_GiB']}
    dump(out/'PREFLIGHT.json',{'checks':checks,'GPU':gpu,'host_available_GiB':host,
                               'disk_free_GiB':disk,'GPU_history_GiB':study['history_GiB'],
                               'GPU_scratch_GiB':GPU_SCRATCH_GIB,
                               'GPU_runtime_reserve_GiB':GPU_RUNTIME_RESERVE_GIB,
                               'GPU_startup_required_GiB':study['startup_GPU_free_GiB'],
                               'host_runtime_reserve_GiB':HOST_RUNTIME_RESERVE_GIB,
                               'ready':all(checks.values())})
    if not all(checks.values()):
        print('GPU free/required GiB',gpu['free_GiB'],study['startup_GPU_free_GiB'],flush=True)
        raise ResourceBlocked('Startup resource check: '+str(checks))
    return gpu


def runtime_resources(cp):
    row = {'GPU_free_GiB':cp.cuda.runtime.memGetInfo()[0]/GIB,'host_available_GiB':host_available(),
           'CuPy_pool_reserved_GiB':cp.get_default_memory_pool().total_bytes()/GIB}
    if row['GPU_free_GiB'] < GPU_RUNTIME_RESERVE_GIB:
        raise ResourceBlocked(f"Runtime GPU free {row['GPU_free_GiB']:.3f} GiB fell below "
                              f"the {GPU_RUNTIME_RESERVE_GIB:.0f} GiB reserve")
    if row['host_available_GiB'] < HOST_RUNTIME_RESERVE_GIB:
        raise ResourceBlocked(f"Runtime host available {row['host_available_GiB']:.3f} GiB fell below "
                              f"the {HOST_RUNTIME_RESERVE_GIB:.0f} GiB reserve")
    return row


def save_npz(path,**arrays):
    tmp = path.with_name(path.stem+'.partial.npz')
    np.savez_compressed(tmp,**arrays)
    tmp.replace(path)
