"""Run the registered P55DK plate/cloud with the installed native WarpX CUDA binary."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
V036 = HERE.parents[1]
CA = 'P55CA_FAIR_H100_20261123'
DL = 'P55DL_DISTANCE_H100_CLOCK_FIX1_20261125'
EQ = 'P55EQ_D072_WARPX_FREE_20261202'
MANIFESTS = {
    CA: '196e2125596b614bbbd3cd3ad9eaa526d326b8ea0f6034ba7509449de45829a1',
    DL: 'a2dd4d56fd3fd8771f4611c8ded5acf453f63059359d50b62c2ba6a35198f529',
    EQ: 'fd75e78e9aa196ae37aa79e9700c1f6b6c27529a7d76aa63c7da9a4c88ea3b9e',
}
GPU_SHA256 = '7f8e77e3e9e158a3d94ebf511cba0d8803385d8b3cd44cde3d85ebcf187ae773'
CASE_SHA256 = 'aaea9e2422d9a49cd569c456796c733d4c26d4961ae15bc8c0d39c52b695743b'
PARTICLES_SHA256 = '47c58f9a2eb0b4a5435726727e9b5fa684f4b41645a28b0a70ff57f717153593'
POSITIONS_SHA256 = 'fad778e75b2a11fbc217a6322ff8441aa8e690dc4a33d06f1e7c6e4188db8c6d'
CASE_ID = 'P55DK_PEC_PLATE_BIMODAL_TOPHAT_V1:D072'
GRID = [168, 168, 336]
PML = 28
STEPS = 1556
HALF_DT = 4.0121525032218136e-13
ARENA_BYTES = 8 * 2**30
FAR = (-0.016, 0.012, -0.07200000000000001)
BOX = ((-.01, -.01, 0.), (.01, .01, .0033333333333333335))
DOMAIN = ((-.04, -.04, -.1), (.04, .04, .06))


class NumericalQualityError(RuntimeError):
    """A physical or diagnostic quality condition did not pass."""


def _digest(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _verify(directory, expected):
    path = directory/'MANIFEST.json'
    if not path.is_file() or _digest(path) != expected:
        raise ValueError(f'Unexpected or missing installed WarpX dependency manifest: {path}')
    for name, declaration in json.loads(path.read_bytes())['files'].items():
        entry = (directory/name).resolve()
        digest = declaration['sha256'] if isinstance(declaration, dict) else declaration
        if directory.resolve() not in entry.parents or not entry.is_file() or _digest(entry) != digest:
            raise ValueError(f'Installed WarpX dependency has an unexpected input: {entry}')


def dependencies(review=None):
    """Import native dependencies in a child that has not loaded JefiPIC."""
    review = HERE.parent if review is None else Path(review).resolve()
    parents = {name: review/name for name in MANIFESTS}
    for name, wanted in MANIFESTS.items():
        _verify(parents[name], wanted)
    sys.path[:0] = [str(parents[name]) for name in (DL, CA, EQ)]
    import case_contract
    import eq_reference
    import resources
    import run_warpx
    import warpx_driver
    import warpx_perf

    ownership = ((case_contract, CA), (eq_reference, EQ), (resources, CA),
                 (run_warpx, CA), (warpx_driver, DL), (warpx_perf, CA))
    for module, owner in ownership:
        if Path(module.__file__).resolve().parent != parents[owner]:
            raise ValueError(f'WarpX child loaded an unexpected {module.__name__}: {module.__file__}')
    return case_contract, eq_reference, resources, run_warpx, warpx_driver, warpx_perf


def registered_case(case, initial, near):
    """Prepare the independent solver's unchanged physical inputs and half clock."""
    if (case.get('case_id') != CASE_ID or case.get('case_sha256') != CASE_SHA256
            or case.get('particle_sha256') != PARTICLES_SHA256 or case.get('steps') != 778
            or case.get('dt_s') != 2*HALF_DT or case.get('warpx_grids') != [GRID]
            or case.get('warpx_pml_cells') != [PML]
            or case.get('particles_per_species') != 42168):
        raise ValueError('The WarpX comparison needs the archived P55DK case identity and outer clock')
    np.testing.assert_array_equal(case['domain_m'], DOMAIN)
    np.testing.assert_array_equal(case['box_m'], BOX)
    np.testing.assert_array_equal(case['probes_m'], [FAR])
    if (initial.shape != (42168, 3) or initial.dtype != np.float64
            or sha256(initial.astype('<f8',copy=False).tobytes()).hexdigest() != POSITIONS_SHA256):
        raise ValueError('WarpX needs the complete exact P55DK particle coordinate array')
    reference_parameters = dict(macro_weight=51069.85538055605, electron_mass_kg=9.1093837139e-31,
                                ion_mass_kg=2.67619508152e-26, charge_C=1.602176634e-19,
                                drive_axis='z', drive_V_m=100000.0, drive_duration_s=1.6e-10)
    if any(case.get(key) != value for key,value in reference_parameters.items()):
        raise ValueError('WarpX species constants or applied drive differ from P55DK')
    near = np.asarray(near, dtype=np.float64)
    if near.shape != (3,3) or not np.isfinite(near).all() or len(np.unique(near,axis=0)) != 3:
        raise ValueError('Expected three distinct registered near field probes')
    points = np.concatenate((np.asarray([FAR]),near))
    lo, hi = np.asarray(DOMAIN)
    box_lo, box_hi = np.asarray(BOX)
    spacing = (hi-lo)/GRID
    edges = (np.asarray(BOX)-lo)/spacing
    np.testing.assert_allclose(edges,np.rint(edges),atol=2e-12,rtol=0.)
    np.testing.assert_allclose(spacing*PML,.08/6.,atol=2e-16,rtol=0.)
    clearance = np.minimum(points-lo,hi-points)
    plate_distance = np.linalg.norm(np.maximum(np.maximum(box_lo-points,points-box_hi),0.),axis=1)
    if np.any(clearance <= 8*spacing) or np.any(plate_distance <= spacing.max()):
        raise ValueError('A shared probe lacks vacuum clearance from the PEC or outer boundaries')
    cfg = dict(case,steps=STEPS,dt_s=HALF_DT,warpx_blocking_factor=4,
               probes_m=points.tolist(),near_probe_count=3)
    geometry = dict(grid=GRID,dt_s=HALF_DT,steps=STEPS,probes_m=points.tolist(),
                    physical_spacing_m=spacing.tolist(),pml_cells=PML,
                    pml_thickness_m=(spacing*PML).tolist(),
                    plate_Yee_edge_indices=np.rint(edges).astype(int).tolist(),
                    minimum_domain_clearance_m=float(clearance.min()),
                    minimum_plate_clearance_m=float(plate_distance.min()))
    return cfg, points, geometry


def build_deck(path, case, initial, near, branch, native, verify_case):
    """Write the frozen CA-style deck and the registered AMReX arena option."""
    if branch not in ('PEC', 'FREE'):
        raise ValueError(f'Unknown WarpX branch: {branch}')
    cfg, points, geometry = registered_case(case,initial,near)
    # The installed helper validates one far probe. All four points already
    # passed the same, tighter eight-cell/vacuum clearance check above.
    verify_case({**cfg,'probes_m':points[:1].tolist()},initial)
    native.build_input(path,cfg,initial,0,branch=='PEC',STEPS)
    text = path.read_bytes()
    original = b'amr.blocking_factor = 8\n'
    if text.count(original) != 1 or b'amrex.the_arena_init_size' in text:
        raise ValueError('WarpX input template or arena configuration changed')
    text = text.replace(original,b'amr.blocking_factor = 4\n',1)
    text += f'amrex.the_arena_init_size = {ARENA_BYTES}\n'.encode('ascii')
    path.write_bytes(text)
    return cfg,points,geometry,sha256(text).hexdigest()


def _counts_receipt(out, write_json):
    """Keep a compact account of count events even if the strict collector fails."""
    path = out/'reduced'/'number.txt'
    if not path.is_file():
        return
    table = np.loadtxt(path,skiprows=1,ndmin=2)
    if table.shape != (STEPS+1,8) or not np.isfinite(table).all():
        return
    changes = []
    for step in np.flatnonzero(np.any(np.diff(table[:,3:5],axis=0),axis=1))+1:
        changes.append(dict(step=int(table[step,0]),time_s=float(table[step,1]),
                            counts=table[step,3:5].tolist()))
    write_json(out/'WARPX_PARTICLE_COUNTS.json',dict(initial_counts=table[0,3:5].tolist(),
               minimum_counts=table[:,3:5].min(axis=0).tolist(), events=changes,
               original_count_gate=bool(np.all(table[:,3:5]==42168))))


def run(case, initial, near, branch, out, gpu, *, review=None, v036=None):
    """Run one native PEC or FREE worker and return full compact observables."""
    start = perf_counter()
    contract, eq, resources, native, driver, audit = dependencies(review)
    uuid = gpu['uuid']
    if os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise resources.ResourceBlocked('WarpX child CUDA visibility differs from the selected UUID')
    for key in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','PMIX_SIZE'):
        if os.environ.get(key,'1') != '1':
            raise resources.ResourceBlocked('Launch the plate WarpX branch without mpiexec')
    out = Path(out).resolve(strict=True)
    for path in ('inputs','run.log','reduced','warpx_used_inputs','OBSERVABLES.npz'):
        if (out/path).exists():
            raise FileExistsError(f'Expected a new WarpX attempt directory: {out/path}')
    exe, origin = driver.find_executable(V036 if v036 is None else Path(v036))
    executable_hash = _digest(exe)
    if executable_hash != GPU_SHA256:
        raise ValueError('Expected the original independent WarpX 26.11 CUDA double-precision binary')
    startup = resources.check_resources(uuid,out,report_path=out/'WARPX_START_RESOURCES.json')
    device = startup['GPU']
    if device['uuid'] != uuid or 'H100' not in device['name']:
        raise resources.ResourceBlocked('Select an H100 device for the plate reference')
    path = out/'inputs'
    cfg,points,geometry,input_hash = build_deck(path,case,initial,near,branch,native,audit.verify_case)
    env = dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_PROC_BIND='false',
               OMP_NUM_THREADS=str(len(os.sched_getaffinity(0))))
    launch_elapsed = perf_counter()-start
    log, telemetry = driver._run_native(exe,path,out,env,uuid,device['free_GiB'])
    run_log = log.read_text(encoding='utf-8',errors='replace')
    native_receipt = eq.validate_native_log(run_log,backend='cuda',steps=STEPS)
    if (telemetry['native_PID_on_selected_GPU'] is None
            and telemetry['GPU_activity_check']['solver_activity'] is None):
        raise resources.ResourceBlocked('Native WarpX worker was not observed on the assigned device')
    used = out/'warpx_used_inputs'
    effective = eq.validate_used_inputs(used,path)
    expected_eb = '-1' if branch=='FREE' else None
    actual_eb = effective['registered']['warpx.eb_implicit_function']
    if (branch=='FREE' and actual_eb != expected_eb) or (branch=='PEC' and 'min(' not in actual_eb):
        raise ValueError('Effective WarpX PEC/FREE embedded-boundary mode changed')
    if _digest(path) != input_hash or _digest(exe) != executable_hash:
        raise ValueError('Input deck or WarpX executable changed during the run')
    _counts_receipt(out,contract.write_json)
    try:
        arrays = eq.collect(out,steps=STEPS,points=points)
    except (AssertionError,ValueError) as exc:
        raise NumericalQualityError(f'WarpX {branch} original count, clock or output gate failed: {exc}') from exc
    receipt = dict(status='COMPLETE',branch=branch,engine='WarpX CUDA ECT FP64',
                   case_id=case['case_id'],case_sha256=CASE_SHA256,particle_sha256=PARTICLES_SHA256,
                   native=native_receipt,effective=effective,geometry=geometry,executable=str(exe),
                   executable_sha256=executable_hash,executable_origin=origin,
                   inputs_sha256=input_hash,used_inputs_sha256=_digest(used),
                   observations_sha256=_digest(out/'OBSERVABLES.npz'),GPU_start=device,
                   CPU_cores=sorted(os.sched_getaffinity(0)),arena_initial_bytes=ARENA_BYTES,
                   native_process_wall_s=telemetry['wall_s'],setup_wall_s=launch_elapsed,
                   observed_process_peak_GPU_GiB=telemetry['GPU_solver_sampled_peak_GiB'],
                   measured_process_peak_scope='sampled by nvidia-smi',
                   complete_wrapper_wall_s=perf_counter()-start,steps=STEPS,**telemetry)
    contract.write_json(out/'WARPX_RUNTIME.json',receipt)
    return arrays,receipt
