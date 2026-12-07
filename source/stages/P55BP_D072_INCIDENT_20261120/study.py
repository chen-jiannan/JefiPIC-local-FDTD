"""P55BK distance-only workload and its physical sampling contract."""

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from case_contract import C, HERE, read_case

import os

BASE = Path(os.environ.get("JEFIPIC_DATA_GENERATION", "data_generation")).expanduser().resolve()
V036 = BASE / 'V036_farfield_distance_observation_scaling_V2'
STAGE = V036 / 'V036_P54_25K_ONLINE_PILOT/p55bo_jefi_only'
LABELS = ('D032', 'D072')
TARGET = .05
CASE_SHA = 'e16e0d81a0ffdbaac8b32aa6cc9886c9843904384075fc1d401e89bc5f5b539f'


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(8 * 2**20), b''):
            digest.update(data)
    return digest.hexdigest()


def verify_delivery():
    manifest = HERE / 'MANIFEST.json'
    data = json.loads(manifest.read_text(encoding='utf-8'))['files']
    for name, digest in data.items():
        p = HERE / name
        if not p.is_file() or sha_file(p) != digest:
            raise ValueError('P55BO package SHA256 mismatch: ' + name)
    return sha_file(manifest)


def frozen_backend():
    expected = json.loads((HERE / 'FROZEN_SOURCES.json').read_text(encoding='utf-8'))
    for name, digest in expected.items():
        p = Path(name)
        if not p.is_file() or sha_file(p) != digest:
            raise ValueError('P55BK server source missing or changed: ' + name)
    return expected


def study_plan():
    base, initial = read_case()
    if base['case_sha256'] != CASE_SHA or base['timefactor'] != 4:
        raise ValueError('Unexpected parent P55BK case or TF4')
    dt = base['dt_s']
    box = np.asarray(base['box_m'])
    center = box.mean(axis=0)
    original = np.array(base['probes_m'][4])
    gridnear = np.arange(437, 601, dtype=np.int64) * dt
    emitted = gridnear - np.linalg.norm(original - center) / C
    branches, targets, geometry = {}, {}, {}
    for label, dz in zip(LABELS, (0., .040)):
        case = copy.deepcopy(base)
        case['domain_m'][0][2] -= dz
        # Extend the P55BK p4 ray from the PEC center without changing its direction.
        point = center + (original - center) * (1. + dz / (center[2] - original[2])) if dz else original.copy()
        case['probes_m'] = [point.tolist()]
        case['near_probe_count'] = 0
        case['warpx_grids'] = [[144, 144, 216 + int(round(dz / (.080 / 144)))]]
        case['warpx_pml_cells'] = [24]
        case['study_distance'] = label
        case['case_id'] = base['case_id'] + ':P55BO:' + label
        distance = float(np.linalg.norm(point - center))
        t = emitted + distance / C if dz else gridnear.copy()
        domains = np.asarray(case['domain_m'])
        probes_to_boundary = np.minimum(point - domains[0], domains[1] - point)
        near = float(np.linalg.norm(np.maximum(np.maximum(box[0] - point, point - box[1]), 0.)))
        far = float(np.linalg.norm(np.maximum(np.abs(box[0] - point), np.abs(box[1] - point))))
        h_w = (domains[1] - domains[0]) / case['warpx_grids'][0]
        if (np.any(probes_to_boundary <= 8 * h_w) or near / C <= 2 * dt
                or np.max(np.abs(h_w - h_w[0])) > 2e-16):
            raise ValueError('Unsafe probe placement, common Yee lattice, or surface history coverage')
        if not np.allclose((box - domains[0]) / h_w, np.rint((box - domains[0]) / h_w), atol=1e-11, rtol=0):
            raise ValueError('The PEC left the common 144-grid lattice')
        last_coarse = math.ceil((t[-1] - near / C + dt / 4) / dt)
        if t[0] <= far / C or last_coarse >= math.floor(t[-1] / dt):
            raise ValueError('Observation could read an unavailable/provisional surface frame')
        branches[label], targets[label] = case, t
        cells = np.array(case['warpx_grids'][0], dtype=np.int64)
        geometry[label] = dict(nominal_d2_normal_m=abs(float(point[2]) - box[0, 2]),
                               shortest_PEC_distance_m=near, center_distance_m=distance,
                               observer_m=point.tolist(), physical_domain_m=domains.tolist(),
                               minimum_probe_to_physical_boundary_m=float(np.min(probes_to_boundary)),
                               physical_grid=cells.tolist(), physical_cells=int(np.prod(cells)),
                               coverage_from_PEC_center_emission_window_s=emitted[[0,-1]].tolist(),
                               observation_window_s=t[[0,-1]].tolist(),
                               full_surface_retarded_time_bounds_s=[float(t[0] - far / C), float(t[-1] - near / C)],
                               last_required_surface_coarse_frame=last_coarse)
    steps = int(math.ceil(max(t[-1] for t in targets.values()) / dt))
    for case in branches.values():
        case['steps'] = steps
    cfg = dict(study_id='P55BO_P55BK_TWO_DISTANCE_TOTAL_FIELD', branches=branches, sample_times_s=targets,
               dt_s=dt, rounds=steps, relative_target=TARGET, observation_samples=164, observation_count=1,
               geometry=geometry, PEC_center_m=center.tolist(), common_emission_window_s=emitted[[0, -1]].tolist(),
               observer_ray_unit=((original - center) / np.linalg.norm(original - center)).tolist(),
               old_source_gate=base['old_source_gate'], new_Jefi_local_h_m=.5*base['local_h_norm']*base['length_scale_m'],
               new_Jefi_local_dt_s=.5*dt)
    return cfg, initial


