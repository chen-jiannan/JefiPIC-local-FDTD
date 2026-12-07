"""Shared SI geometry, initial cloud, drive and output clock."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

HERE = Path(__file__).resolve().parent
CASE_PATH = HERE / 'CASE.json'
PARTICLES = HERE / 'case/particles.npz'
C = 299792458.0
EPS0 = 8.8541878128e-12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def numpy_json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Unsupported report value: {type(value).__name__}')


def write_json(path, value):
    path = Path(path)
    payload = json.dumps(value, indent=2, allow_nan=False, default=numpy_json_value) + '\n'
    tmp = None
    try:
        with NamedTemporaryFile(mode='w', prefix='.' + path.name, suffix='.tmp', dir=path.parent,
                                encoding='utf-8', newline='\n', delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(payload)
        tmp.replace(path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def read_case():
    cfg = json.loads(CASE_PATH.read_text(encoding='utf-8'))
    if sha(PARTICLES) != cfg['particle_sha256']:
        raise ValueError('Shared particle bank SHA256 differs')
    with np.load(PARTICLES, allow_pickle=False) as a:
        x = a['positions_m']
    if x.shape != (cfg['particles_per_species'], 3) or not np.isfinite(x).all():
        raise ValueError('Incomplete paired SI particle coordinates')
    L = cfg['length_scale_m']
    dt = cfg['local_cfl'] / np.sqrt(3. / cfg['local_h_norm']**2)
    cfg.update(dt_norm=float(dt), dt_s=float(dt * L / C), case_sha256=sha(CASE_PATH))
    domain, box = np.array(cfg['domain_m']), np.array(cfg['box_m'])
    cells = np.asarray(cfg['warpx_grids'])
    w = (domain[1] - domain[0]) / cells
    np.testing.assert_allclose(w, np.repeat(w[:, :1], 3, axis=1), rtol=1e-14, atol=0)
    np.testing.assert_allclose(w[0] * cfg['warpx_pml_cells'][0], w[1] * cfg['warpx_pml_cells'][1], atol=1e-15)
    for h in w:
        idx = (box - domain[0]) / h
        np.testing.assert_allclose(idx, np.rint(idx), atol=2e-13, rtol=0)
        if C * cfg['dt_s'] >= np.min(h) / np.sqrt(3):
            raise ValueError('WarpX common dt exceeds the Yee CFL bound')
    return cfg, np.asarray(x, dtype=np.float64)


def drive(cfg, t_si):
    if 0. < t_si < cfg['drive_duration_s']:
        return cfg['drive_V_m'] * np.sin(np.pi * t_si / cfg['drive_duration_s'])**2
    return 0.
