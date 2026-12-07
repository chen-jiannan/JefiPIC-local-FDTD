"""Run the P55DH D072 loop with device-resident surface mapping and TF4."""
from copy import deepcopy
import hashlib
import importlib.util
import sys
from time import perf_counter
from pathlib import Path

import numpy as np

from case_contract import C, EPS0, drive
from gpu_yee import GpuYee
from gpu_mapper import DeviceSurfaceHistory, SurfaceAuditFailure
from online_half_k import OnlineHalfCurrent
from comparison_face_interop import CT_SEAL_SHA256
from comparison_face_rho_support import CZ_SEAL_SHA256
from comparison_particle_j_reduce import CU_SEAL_SHA256, same_face_runtime
from comparison_rho_online import CV_SEAL_SHA256, CX_DIAGNOSTIC_SHA256, CX_SEAL_SHA256
from face_interop import FaceInterop
from face_early_ab import expected_launches_by_face
from face_rho_support_ab import ACTIVATION_LOCAL_STEP
from particle_j_early_ab import ACTIVATION_COARSE_STEP
from rho_online_evidence import OnlineRhoAudit
from v032_interop import InteropIneligible, V032Interop
from v032_profile import SOURCE_SHA256



import os

BASE = Path(os.environ.get("JEFIPIC_DATA_GENERATION", "data_generation")).expanduser().resolve()
V036 = BASE / 'V036_farfield_distance_observation_scaling_V2'
JROOT = BASE / 'JefiPIC-charge_conservation'
RUNTIME = BASE / 'JefiPIC_Benchmark_A_Gate3_A0v004_refinedPEC_v008/v023_runtime'
HOST = RUNTIME / 'vendor/local_fdtd'
CC_PATH = V036 / 'v032_tools/200_cc_cic_face_deposition_v032.py'
SJ_PATH = V036 / 'v032_tools/201_staggered_jefi_v61_timeindex_v032.py'
COMMON_PATH = V036 / 'v035_tools/222_v035_common.py'
V036_SPARSE_FILES = {
    'v036_fixed_index_mask_kernels.py': 'b0267d64a41f342845cb7e5543af1e00ec289d0c1c6520bd294ff3a2eee69061',
    'v036_realtime_cic_audit.py': 'c41ebf95f5347b13a430d8ea21f5bd72629d36d14b4b354d4b69110c3f366f39',
}
INTEROP_ACTIVATION_STEP = 96


class InteropStopped(RuntimeError):
    """A short diagnostic stopped before the candidate closed loop was qualified."""


SURFACE_CHARGE_COLUMNS = (
    'old_total', 'new_total', 'incident', 'scattered_closed',
    'scattered_volume', 'absolute_scattered_closed',
)
LOCAL_STAGE_COLUMNS = (
    'six_face_incident', 'Yee_CPML', 'PEC_boundary',
    'surface_extraction', 'local_field_diagnostics',
)


class SurfaceChargeAudit:
    """Finalize the original sigma/K sample and retain scalar diagnostics."""

    def __init__(self, cp, case, geom, steps, length_scale, field_scale, box_m, *, extractor_factory):
        self.cp = cp
        self.extractor = extractor_factory(cp, case, geom)
        self.half_k = OnlineHalfCurrent(self.extractor, coarse_steps=steps)
        self.area = np.asarray(case.area_weight)
        center_z_m = np.mean(np.asarray(box_m)[:, 2])
        self.axial_area_m = self.area * (case.xyz[:, 2] * length_scale - center_z_m)
        self.axial_area_gpu = cp.asarray(self.axial_area_m)
        self.charge_scale_C = EPS0 * field_scale * length_scale**2
        self.charge_C = np.empty((steps, len(SURFACE_CHARGE_COLUMNS)))
        self.pz_C_m = np.empty((steps, 2))
        self.integral_Kz_A_m = np.empty(steps)
        self.mapper_defects = np.empty((steps, 3))
        self.transfer_gate = np.empty(steps)
        self.surface_values = 4 * case.N
        self.publication = cp.empty(self.surface_values + 6, dtype=cp.float64)
        self.captured = None
        self.count = 0

    def capture(self, local_tick, fields, incident):
        if self.captured is not None or local_tick != 2 * self.count:
            raise RuntimeError('Yee sigma sample did not arrive on the original even clock')
        half = self.half_k.sample(local_tick, fields)
        sigma, flux = self.extractor.sample_closed_sigma(fields, incident)
        legacy = self.extractor.sample_legacy_sigma(fields, incident)
        # Keep only the scalar legacy diagnostics used by P55CC.
        self.captured = (incident, half, sigma, flux,
                         self.cp.sum(legacy * self.extractor.area), self.cp.sum(legacy * self.axial_area_gpu))

    def finalize(self, local_tick, fields):
        if self.captured is None or local_tick != 2 * self.count + 1:
            raise RuntimeError('Closed Yee sigma is not aligned with finalized original K')
        incident, half, sigma, flux, old_charge, old_pz = self.captured
        current_half = self.half_k.sample(local_tick, fields)
        packed_sigmaK = self.publication[:self.surface_values].reshape(-1, 4)
        packed_sigmaK[:, 0] = sigma
        packed_sigmaK[:, 1:] = self.extractor.finish_current(incident, half, current_half)
        diagnostics = self.publication[self.surface_values:]
        diagnostics[:4] = flux[:4]
        diagnostics[4] = old_charge
        diagnostics[5] = old_pz
        self.captured = None

    def record(self, metrics):
        charge, dipole, kz, defects, transfer_gate = metrics
        row = self.count
        self.charge_C[row] = self.charge_scale_C * charge
        self.pz_C_m[row] = self.charge_scale_C * dipole
        self.integral_Kz_A_m[row] = self.charge_scale_C * C * kz
        self.mapper_defects[row] = defects
        self.transfer_gate[row] = transfer_gate
        self.count += 1


def grid(shape, spacing, lower):
    return dict(shape=tuple(map(int, shape)), spacing=(float(spacing),) * 3,
                left_boundary=tuple(map(float, lower)))


def geometry(cfg):
    """All original Yee nodal faces, x-/x+/y-/y+/z-/z+, with trapezoid areas."""
    box = np.array(cfg['box_m']) / cfg['length_scale_m']
    h = cfg['local_h_norm']
    shape = np.rint((box[1] - box[0]) / h).astype(int) + 1
    np.testing.assert_allclose(box[0] + (shape - 1) * h, box[1], atol=1e-14, rtol=0)
    nxyz = [box[0, k] + np.arange(shape[k]) * h for k in range(3)]
    positions, normals, areas, sizes, specs = [], [], [], [], []
    for face in range(6):
        axis, side = divmod(face, 2)
        coords = nxyz.copy()
        coords[axis] = np.array([box[side, axis]])
        xyz = np.stack(np.meshgrid(*coords, indexing='ij'), axis=-1).reshape(-1, 3)
        unit = np.eye(3)[axis] * (2 * side - 1)
        face_shape = [len(arr) for arr in coords]
        size = [n for k, n in enumerate(face_shape) if k != axis]
        u, v = (np.ones(n) for n in size)
        u[[0, -1]] = v[[0, -1]] = .5
        positions.append(xyz)
        normals.append(np.broadcast_to(unit, xyz.shape))
        areas.append((h * h * np.outer(u, v)).ravel())
        sizes.append(size)
        specs.append(grid(face_shape, h, xyz[0] - h / 2))
    faces = np.array(sizes)
    offsets = np.r_[0, np.cumsum(faces.prod(axis=1))]
    source_spec = grid(shape, h, box[0] - h / 2)
    source_spec['physical_surface_bounds'] = box.T.ravel().tolist()
    return np.concatenate(positions), np.concatenate(normals), np.concatenate(areas), faces, offsets, specs, source_spec


def register_face_normals(specs, case):
    tagged = []
    for face, spec in enumerate(specs):
        normals = case.normal[case.face_slice(face)]
        normal = normals[0]
        axis = int(np.argmax(np.abs(normal)))
        aligned = abs(normal[axis]) == 1. and np.count_nonzero(normal) == 1
        aligned = aligned and spec['shape'][axis] == 1 and np.all(normals == normal)
        # Keep the full query for groups that lack a single Cartesian normal.
        tagged.append({**spec, 'normal_axis': axis if aligned else None})
    return tuple(tagged)


def load_frozen():
    sys.path[:0] = [str(JROOT), str(RUNTIME), str(HOST)]
    # Ray is an unused import in the original single-process EMsolver.
    try:
        import ray
    except ImportError:
        import types
        sys.modules['ray'] = types.ModuleType('ray')
    import cupy as cp
    from EMsolver import cuda_functions
    from EMsolver.solver import EMsolver
    from Particle_transport.main import pic_transport
    from jefipic_support.streaming_local import StreamingLocalFDTD
    from jefipic_support.source_mapper import SurfaceSourceMapper
    from jefipic_local_fdtd.case import SurfaceCase, build_local_geometry, validate_geometry
    from jefipic_local_fdtd.solver3d import SolverConfig

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load(CC_PATH, 'p55bk_deposit')
    load(SJ_PATH, 'p55bk_staggered')
    load(COMMON_PATH, 'p55bk_v035')
    for name, expected in V036_SPARSE_FILES.items():
        path = V036 / 'v035_tools' / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'P55C frozen V036 sparse source changed: {path}')
        load(path, Path(name).stem)
    return (cp, cuda_functions, EMsolver, pic_transport, StreamingLocalFDTD,
            SurfaceSourceMapper, SurfaceCase, build_local_geometry, validate_geometry, SolverConfig)


class Queries:
    """Keep the original observation lattice and choose the native kernel only on PEC faces."""
    def __init__(self, cp, cf, sj, masked, dt, length):
        self.cp, self.cf, self.sj, self.masked, self.dt, self.length = cp, cf, sj, masked, dt, length

    def native_grid(self, native_faces, source, obs, no, tick, normal_axis, support):
        widths = [a.shape[1] for a in native_faces] if support is None else [a.size for a in support]
        pair_count = no * sum(width for axis, width in enumerate(widths) if axis != normal_axis)
        args = (*native_faces, self.length, self.dt, tick * self.dt, *source['shape'], no, *obs['shape'],
                *obs['spacing'], *source['spacing'], *obs['left_boundary'], *source['left_boundary'])
        return (pair_count + 127) // 128, args

    def __call__(self, hist, source, obs, tick, native_faces=None, indices=None, *,
                 native_kernel=None, normal_axis=None, masked_native_kernel=None, center_kernel=None,
                 masked_center_kernel=None, native_support=None, native_reduction=None, events=None,
                 masked_native_support=None, rho_only=False, face_adapter=None,
                 masked_native_reduction=None, native_only=False, reduction_launches=None,
                 rho_source_ids=None, rho_launches=None, face_launches=None,
                 face_rho_source_ids=None, face_rho_dispatches=None):
        cp = self.cp
        ns, full_no = (int(np.prod(s['shape'])) for s in (source, obs))
        no = full_no if indices is None else len(indices)
        coeff = float(np.prod(source['spacing'])) / (4. * np.pi)
        vals = [cp.zeros(no, dtype=cp.float64) for _ in range(6)]
        volume_pairs = ns * no
        volume_args = (*hist, self.length, 0, self.dt, tick * self.dt,
                       full_no, ns, *obs['shape'], *source['shape'],
                       *obs['spacing'], *source['spacing'], *obs['left_boundary'], *source['left_boundary'],
                       *vals, coeff, -coeff, 1., volume_pairs, 0)
        blocks = (volume_pairs + 31) // 32
        if events is not None:
            start = cuda_event(cp)
        if rho_only and not ((indices is None and center_kernel is not None)
                             or (indices is not None and masked_center_kernel is not None)):
            raise ValueError('Rho-only diagnostics require a registered face or particle query')
        if native_only and (rho_only or indices is None or masked_native_support is None):
            raise ValueError('Native-current isolation requires a direct CIC particle query')
        if masked_native_reduction is not None and masked_native_support is None:
            raise ValueError('Particle current reduction requires the original native support')
        if (rho_source_ids is not None or rho_launches is not None) and (
                indices is None or masked_center_kernel is None or native_only):
            raise ValueError('Compact rho or its coverage audit requires the original global CIC observations')
        if face_adapter is not None and (indices is not None or center_kernel is None
                or native_faces is None or native_kernel is None or native_support is None
                or native_reduction is None or masked_native_support is not None or native_only):
            raise ValueError('Explicit array views are scoped to the original six-face rho and J kernels')
        if (face_launches is not None or face_rho_source_ids is not None or face_rho_dispatches is not None) and face_adapter is None:
            raise ValueError('Six-face live launch evidence requires the checked adapter')
        if native_only:
            # The isolated contribution uses independent zeroed outputs.
            pass
        elif center_kernel is not None:
            if indices is not None:
                raise ValueError('The six-face rho specialization requires an unmasked face lattice')
            if face_rho_source_ids is not None:
                volume_pairs = no * len(face_rho_source_ids)
                blocks = (volume_pairs + 31) // 32
            extra = () if face_rho_source_ids is None else (face_rho_source_ids,)
            if blocks:
                _face_launch(face_adapter, center_kernel, (blocks, 32), hist[0], self.length,
                             self.dt, tick * self.dt, *obs['shape'], *source['shape'], *obs['spacing'],
                             *source['spacing'], *obs['left_boundary'], *source['left_boundary'],
                             *vals[:3], 1., volume_pairs, *extra, recorded=face_launches)
            if face_rho_dispatches is not None:
                face_rho_dispatches.append((face_rho_source_ids, volume_pairs, blocks))
        elif masked_center_kernel is not None:
            if indices is None:
                raise ValueError('The particle rho specialization requires original global CIC node IDs')
            if rho_source_ids is not None:
                volume_pairs = no * len(rho_source_ids)
                blocks = (volume_pairs + 31) // 32
            extra = () if rho_source_ids is None else (rho_source_ids,)
            if blocks:
                masked_center_kernel[blocks, 32](hist[0], self.length, self.dt, tick * self.dt, ns,
                                                 *obs['shape'], *source['shape'], *obs['spacing'], *source['spacing'],
                                                 *obs['left_boundary'], *source['left_boundary'], *vals[:3], 1.,
                                                 volume_pairs, indices, *extra)
            if rho_launches is not None:
                rho_launches.append((indices, rho_source_ids, volume_pairs, blocks))
        elif indices is None:
            self.cf.Jefimenko_kernel[blocks, 32](*volume_args)
        else:
            self.masked.masked_production_Jefimenko_kernel[blocks, 32](*volume_args, indices)
        if events is not None:
            center_end = cuda_event(cp)
        if native_faces is not None and not rho_only:
            support = native_support if masked_native_support is None else masked_native_support
            blocks, face_grid = self.native_grid(native_faces, source, obs, no, tick, normal_axis, support)
            if masked_native_support is not None:
                if (indices is None or masked_native_kernel is None or normal_axis is not None
                        or native_support is not None or native_reduction is not None):
                    raise ValueError('Particle native support requires an original global CIC query')
                threads = 128
                if masked_native_reduction is not None:
                    count_blocks, threads = masked_native_reduction
                    blocks = count_blocks(no, masked_native_support)
                if blocks:
                    masked_native_kernel[blocks, threads](*face_grid, *masked_native_support, *vals, 1., indices)
                    if reduction_launches is not None:
                        reduction_launches.append(blocks)
            elif native_support is not None:
                if indices is not None or native_kernel is None:
                    raise ValueError('Native support is scoped to the six-face incidence queries')
                if native_reduction is not None:
                    count_blocks, threads = native_reduction
                    if normal_axis is None:
                        reduce_blocks = count_blocks(no, native_support)
                        if reduce_blocks:
                            _face_launch(face_adapter, native_kernel, (reduce_blocks, threads),
                                         *face_grid, *native_support, *vals, 1., recorded=face_launches)
                    else:
                        reduce_blocks = count_blocks(no, native_support, normal_axis)
                        if reduce_blocks:
                            _face_launch(face_adapter, native_kernel, (reduce_blocks, threads),
                                         *face_grid, *native_support, *vals[:3], 1., normal_axis,
                                         recorded=face_launches)
                elif blocks and normal_axis is None:
                    native_kernel[blocks, 128](*face_grid, *native_support, *vals, 1.)
                elif blocks:
                    native_kernel[blocks, 128](*face_grid, *native_support, *vals[:3], 1., normal_axis)
            elif normal_axis is not None:
                if indices is not None or native_kernel is None:
                    raise ValueError('Tangential query requires the original fixed face lattice')
                native_kernel[blocks, 128](*face_grid, *vals[:3], 1., normal_axis)
            elif indices is None:
                launch = self.sj.staggered_current_atomic_v61 if native_kernel is None else native_kernel
                launch[blocks, 128](*face_grid, *vals, 1.)
            else:
                launch = (self.masked.masked_staggered_current_atomic_v61 if masked_native_kernel is None
                          else masked_native_kernel)
                launch[blocks, 128](*face_grid, *vals, 1., indices)
        if events is not None:
            events.append((start, center_end, cuda_event(cp)))
        return cp.stack([a * (coeff if k < 3 else -coeff) for k, a in enumerate(vals)], axis=1)


def _face_launch(adapter, dispatcher, config, *args, recorded=None):
    if adapter is None:
        dispatcher[config](*args)
    else:
        adapter.launch(dispatcher, config, *args)
    if recorded is not None:
        recorded.append(config)


def buffer(s):
    return s.rho_GPU, s.Jx_GPU, s.Jy_GPU, s.Jz_GPU


def causal_distances(cfg, point):
    """Conservative distance from the physical cuboid to any source-grid point."""
    L = cfg['length_scale_m']
    box = np.asarray(cfg['box_m']) / L
    lo = np.asarray(cfg['jefi_source_left_norm'])
    hi = lo + cfg['jefi_source_h_norm'] * np.asarray(cfg['jefi_source_shape'])
    p = point / L
    a = np.linalg.norm(np.maximum(np.maximum(lo - box[1], box[0] - hi), 0.))
    b = np.linalg.norm(np.maximum(np.maximum(box[0] - p, p - box[1]), 0.))
    c = np.linalg.norm(np.maximum(np.maximum(lo - p, p - hi), 0.))
    if not min(a, b, c) > 2 * cfg['dt_norm']:
        raise ValueError('Surface/probe/volume separation does not exclude provisional-history reads')
    return dict(incident_to_surface_m=float(a * L), surface_to_push_grid_m=float(a * L),
                surface_to_probe_m=float(b * L), incident_to_probe_m=float(c * L))


def live_mask(cp, audit, pic, read, bad, expected):
    read.fill(0)
    bad.fill(0)
    for s in range(2):
        count = len(pic.pos[s])
        if count != expected:
            raise RuntimeError(f'Particle count changed before mask: species {s}')
        blocks = (count + pic.threadsperblock - 1) // pic.threadsperblock
        audit._mark_find_em_cic_reads[blocks, pic.threadsperblock](
            pic.pos[s], count, pic.nx, pic.ny, pic.nz, pic.dx, pic.dy, pic.dz,
            pic.left_bound_x, pic.left_bound_y, pic.left_bound_z,
            pic.right_bound_x, pic.right_bound_y, pic.right_bound_z, read, bad)
    ids = cp.flatnonzero(read)
    if int(bad[0].item()) or not len(ids):
        raise RuntimeError('Invalid live original-grid CIC read set before Boris step')
    return ids


def check_sparse_fields(cp, query, specs, histories, native, samples, F):
    """Untimed diagnostic against full-lattice values on sealed history slices."""
    crop, surface = specs
    volume, scatter = histories
    rows = []
    for step, index in samples.items():
        ids = cp.asarray(index, dtype=cp.int64)
        current = {'step': step, 'live_nodes': len(index)}
        for name, hist, source, faces in (('incident', volume, crop, native),
                                          ('scatter', scatter, surface, None)):
            full = cp.asnumpy(query(hist, source, crop, step * F, faces)[ids])
            compact = cp.asnumpy(query(hist, source, crop, step * F, faces, indices=ids))
            delta = np.abs(full - compact)
            limit = 1e-10 + 2e-6 * np.abs(full)
            if not np.all(delta <= limit):
                raise RuntimeError(f'Actual six-component masked/full {name} mismatch at step {step}')
            current[name] = {'max_abs_normalized': float(delta.max()),
                             'max_error_over_allowance': float(np.max(delta / limit)),
                             'max_abs_reference': float(np.max(np.abs(full)))}
        rows.append(current)
    return rows


def cuda_event(cp):
    event = cp.cuda.Event()
    event.record()
    return event


def verified_particle_rho_source():
    import particle_rho_kernel
    from particle_rho_zero_kernel import FROZEN_PARTICLE_RHO_SHA256

    source = Path(particle_rho_kernel.__file__).resolve()
    if hashlib.sha256(source.read_bytes()).hexdigest() != FROZEN_PARTICLE_RHO_SHA256:
        raise ValueError('The particle rho candidate requires the measured P55CO center-charge query')
    return source


def run(cfg, initial, guard, archived_runtime, save_interop_status, save_face_status,
        save_particle_status, save_rho_status, save_face_support_status, *, archived_face_support,
        archived_particle_j, da_seal_sha256, db_seal_sha256, dd_seal_sha256, extractor_factory):
    (cp, cf, EMsolver, pic_transport, Local, Mapper, SurfaceCase,
     build_local_geometry, validate_geometry, SolverConfig) = load_frozen()
    from compact_kernel import launch_compact
    from scatter_reduce_kernel import (
        FROZEN_COMPACT_KERNEL_SHA256, launch_compact_reduce,
    )
    from face_rho_kernel import FROZEN_CENTER_SOURCE_SHA256, rho_only_incident_v61
    from face_rho_support_kernel import rho_only_incident_support_v61
    from native_support import NativeSupport
    from native_reduce_kernel import (
        FROZEN_NATIVE_SOURCE_SHA256 as REDUCE_NATIVE_SHA,
        REDUCTION_THREADS, block_count, staggered_current_support_reduce_v61,
    )
    from tangent_reduce_kernel import (
        FROZEN_NATIVE_SOURCE_SHA256 as TANGENT_REDUCE_NATIVE_SHA,
        REDUCTION_THREADS as TANGENT_THREADS, block_count as tangent_block_count,
        staggered_current_support_tangential_reduce_v61,
    )
    from particle_zero_kernel import FROZEN_MASKED_SOURCE_SHA256
    from particle_support_kernel import (
        FROZEN_MASKED_SOURCE_SHA256 as SUPPORT_MASKED_SHA,
        masked_staggered_current_atomic_exact_support_v61,
    )
    from particle_j_reduce_kernel import (
        REDUCTION_THREADS as PARTICLE_J_THREADS, block_count as particle_j_blocks,
        masked_staggered_current_support_reduce_v61,
    )
    from particle_rho_kernel import (
        FROZEN_CENTER_SOURCE_SHA256 as PARTICLE_RHO_CENTER_SHA,
        FROZEN_MASKED_SOURCE_SHA256 as PARTICLE_RHO_MASKED_SHA,
    )
    from particle_rho_zero_kernel import (
        FROZEN_CENTER_SOURCE_SHA256 as ZERO_RHO_CENTER_SHA,
        FROZEN_MASKED_SOURCE_SHA256 as ZERO_RHO_MASKED_SHA,
        masked_rho_only_exact_zero_v61,
    )
    from particle_rho_support import masked_rho_only_exact_support_v61
    from tangent_kernel import FROZEN_NATIVE_SOURCE_SHA256

    if hashlib.sha256(Path(launch_compact.__code__.co_filename).read_bytes()).hexdigest() != FROZEN_COMPACT_KERNEL_SHA256:
        raise RuntimeError('The feedback reduction source differs from the accepted compact query')

    if (REDUCE_NATIVE_SHA != FROZEN_NATIVE_SOURCE_SHA256
            or TANGENT_REDUCE_NATIVE_SHA != FROZEN_NATIVE_SOURCE_SHA256
            or hashlib.sha256(SJ_PATH.read_bytes()).hexdigest() != FROZEN_NATIVE_SOURCE_SHA256):
        raise RuntimeError('The archived native current query differs from the source for this specialization')

    if hashlib.sha256(Path(cf.__file__).read_bytes()).hexdigest() != FROZEN_CENTER_SOURCE_SHA256:
        raise RuntimeError('The loaded center query differs from the frozen rho specialization source')

    verified_particle_rho_source()
    if (PARTICLE_RHO_CENTER_SHA != FROZEN_CENTER_SOURCE_SHA256
            or ZERO_RHO_CENTER_SHA != PARTICLE_RHO_CENTER_SHA
            or ZERO_RHO_MASKED_SHA != PARTICLE_RHO_MASKED_SHA
            or PARTICLE_RHO_MASKED_SHA != FROZEN_MASKED_SOURCE_SHA256
            or SUPPORT_MASKED_SHA != FROZEN_MASKED_SOURCE_SHA256
            or V036_SPARSE_FILES['v036_fixed_index_mask_kernels.py'] != FROZEN_MASKED_SOURCE_SHA256):
        raise RuntimeError('The frozen masked kernel hash differs from the particle specialization source')

    CC, SJ, H, masked, cic = (sys.modules[name] for name in (
        'p55bk_deposit', 'p55bk_staggered', 'p55bk_v035',
        'v036_fixed_index_mask_kernels', 'v036_realtime_cic_audit'))
    cp.cuda.Device(0).use()
    cp.cuda.Stream.null.use()
    guard(cp)
    center_current_audits = []
    adapter = V032Interop(cp, CC)
    interop_status = dict(status='P55CT_RUNTIME_CHECKED', runtime=adapter.runtime,
                          P55CT_reference_seal_sha256=CT_SEAL_SHA256,
                          center_current_zero_audits=center_current_audits,
                          activation_step_zero_based=INTEROP_ACTIVATION_STEP)
    save_interop_status(interop_status)
    face_status = dict(status='P55DE_ARCHIVED_DB_FACE_PROOF_REUSED', runtime=adapter.runtime,
                       P55CZ_reference_seal_sha256=CZ_SEAL_SHA256,
                       P55DA_reference_seal_sha256=da_seal_sha256,
                       P55DB_reference_seal_sha256=db_seal_sha256,
                       P55CU_reference_seal_sha256=CU_SEAL_SHA256,
                       activation_local_step_zero_based=0)

    def stop_interop(status):
        interop_status.update(status=status, last_adapter_report=adapter.report())
        save_interop_status(interop_status)
        face_status.update(status=status)
        save_face_status(face_status)
        raise InteropStopped(status)

    if not adapter.runtime['ready']:
        stop_interop('P55CT_RUNTIME_STREAM_PROOF_UNRESOLVED')
    if not same_face_runtime(adapter.runtime, archived_runtime):
        stop_interop('P55DE_ARCHIVED_DB_RUNTIME_MISMATCH')
    interop_status['status'] = 'P55CT_ARCHIVED_AB_REUSED'
    face_adapter = FaceInterop(cp, adapter.runtime)
    face_status['online_adapter_before_activation'] = face_adapter.snapshot()
    save_face_status(face_status)
    online_face_updates = {'original': 0, 'candidate': 0}
    active_deposit = CC

    steps = int(cfg['steps'])
    L, E0 = cfg['length_scale_m'], cfg['field_scale_V_m']
    F, dt = cfg['timefactor'], cfg['dt_norm']
    points = np.asarray(cfg['probes_m'], dtype=np.float64)
    if points.shape != (1, 3) or not np.isfinite(points).all() or F != 4 or steps < 1:
        raise ValueError('P55BO uses one finite passive probe and the original V032 TF4 clock')
    face_early_launch_counts = np.zeros((2 * steps + 1, 6), dtype=np.int64)
    face_rho_support_pairs = np.zeros_like(face_early_launch_counts)
    face_rho_support_blocks = np.zeros_like(face_early_launch_counts)
    face_rho_support_source_ready_ticks = np.empty(2 * steps + 1, dtype=np.int64)
    distance = causal_distances(cfg, points[0])
    dtf = dt / F
    length = max(32, F * (steps + 2) + 8)
    hs = cfg['jefi_source_h_norm']
    # Source and observation lattices share the same center grid. Every native J
    # point is offset by at least half a cell, so the V6.1 upper history row is written.
    if not 0. < dtf < hs / 2:
        raise ValueError('Native J support needs a particle lattice spaced beyond one fine light step')
    crop = grid(cfg['jefi_source_shape'], hs, cfg['jefi_source_left_norm'])
    lo = cp.asarray(crop['left_boundary'])
    hi = lo + hs * cp.asarray(crop['shape'])
    nodes = int(np.prod(crop['shape']))
    probe = grid((1, 1, 1), hs, points[0] / L - hs / 2)
    weights = cfg['macro_weight']
    charges_si = np.array([-cfg['charge_C'], cfg['charge_C']]) * weights
    masses_si = np.array([cfg['electron_mass_kg'], cfg['ion_mass_kg']]) * weights
    normalized_q = charges_si / (EPS0 * E0 * L**2)
    z = np.zeros_like(initial)
    dx = hs * L
    pic = pic_transport({0: initial, 1: initial}, {0: z, 1: z}, {0: z, 1: z}, cfg['dt_s'], charges_si,
                        np.ones(2), masses_si, *(np.asarray(crop['left_boundary']) * L), *crop['shape'],
                        dx, dx, dx, 0., 0., C, [False] * 3, [False] * 3)
    count = cfg['particles_per_species']
    for s in range(2):
        if len(pic.pos[s]) != count or not bool(cp.all(pic.pos[s] == cp.asarray(initial)).item()) or bool(cp.any(pic.u[s]).item()):
            raise RuntimeError('Particle constructor changed original paired cloud positions or rest state')
    positions = [pic.pos[s] / L for s in range(2)]
    solver = SJ.StaggeredJefimenkoV61(cp, EMsolver, crop, crop, dtf, length)
    incident_hist = buffer(solver.base)
    native = (solver.Jx_face_GPU, solver.Jy_face_GPU, solver.Jz_face_GPU)
    support_owner = NativeSupport(cp, native)
    query = Queries(cp, cf, SJ, masked, dtf, length)
    audit = H.ContinuityAudit()
    rho, jx, jy, jz = CC.deposit_initial_rho_gpu(cp, positions, normalized_q, crop, dtf)
    solver.store_tick(0, rho, jx, jy, jz)
    guard(cp)

    def make_local(variant_cfg, frames):
        fine_cfg = {**variant_cfg, 'local_h_norm': variant_cfg['local_h_norm'] / 2}
        xyz, normals, area, face_shapes, offsets, specs, surface = geometry(fine_cfg)
        times = np.arange(2 * frames + 1) * (dt / 2)
        payload = np.broadcast_to(0., (len(times), len(xyz), 6))
        case = SurfaceCase(HOST, times, payload, None, xyz, normals, np.repeat(np.arange(6), np.diff(offsets)),
                           area, face_shapes, offsets, {'source5_spec': surface})
        geom = build_local_geometry(case, 2 * variant_cfg['local_pml_cells'], 2 * variant_cfg['local_guard_cells'])
        geom_record = validate_geometry(case, geom)
        local_cpu = Local(HOST, case, geom, SolverConfig(cfl=variant_cfg['local_cfl']))
        local = GpuYee(cp, local_cpu)
        surface_charge = SurfaceChargeAudit(
            cp, case, geom, frames, L, E0, variant_cfg['box_m'], extractor_factory=extractor_factory,
        )
        return case, geom_record, local, surface_charge, register_face_normals(specs, case), surface

    case, geom_record, local, surface_charge, specs, surface = make_local(cfg, steps)
    mapper = Mapper(case.area_weight, case.face_shapes, case.face_offsets, surface, case.normal)
    if any(obs['normal_axis'] is None for obs in specs):
        raise RuntimeError('The registered D072 face does not have a single Cartesian normal')

    if (archived_face_support['status'] != 'P55DA_ONLINE_FACE_RHO_SUPPORT_COMPLETE'
            or archived_face_support['all_pass'] is not True
            or archived_face_support['gate']['all_pass'] is not True
            or archived_face_support['activation_local_step_zero_based'] != ACTIVATION_LOCAL_STEP
            or archived_face_support['source_shape'] != list(crop['shape'])):
        stop_interop('P55DB_ARCHIVED_DA_FACE_SUPPORT_PROOF_INVALID')
    face_support_status = deepcopy(archived_face_support)
    face_support_status.update(P55DA_reference_seal_sha256=da_seal_sha256,
                               online_AB_reused=True, new_face_AB_checkpoints=0)
    save_face_support_status(face_support_status)
    online_face_rho_updates = {'original': 0, 'candidate': 0}

    def face_query(obs, tick, boundary_only, events=None, launch_adapter=None, launches=None, *,
                   rho_only=False, face_source_ids=None, rho_dispatches=None):
        axis = obs['normal_axis'] if boundary_only else None
        if axis is None:
            kernel = staggered_current_support_reduce_v61
            reduction = (block_count, REDUCTION_THREADS)
        else:
            kernel = staggered_current_support_tangential_reduce_v61
            reduction = (tangent_block_count, TANGENT_THREADS)
        center = rho_only_incident_v61 if face_source_ids is None else rho_only_incident_support_v61
        return query(incident_hist, crop, obs, tick, native,
                     native_kernel=kernel, normal_axis=axis, events=events,
                     center_kernel=center, native_support=support_owner.indices,
                     native_reduction=reduction, face_adapter=launch_adapter, face_launches=launches,
                     rho_only=rho_only, face_rho_source_ids=face_source_ids,
                     face_rho_dispatches=rho_dispatches)

    if (archived_particle_j['status'] != 'P55DB_ONLINE_PARTICLE_J_EARLY_COMPLETE'
            or archived_particle_j['activation_coarse_step_zero_based'] != ACTIVATION_COARSE_STEP
            or archived_particle_j['gate']['all_pass'] is not True):
        stop_interop('P55DE_ARCHIVED_DB_PARTICLE_J_PROOF_INVALID')
    particle_status = deepcopy(archived_particle_j)
    particle_status.update(P55DB_reference_seal_sha256=db_seal_sha256,
                           online_AB_reused=True, new_particle_J_AB_checkpoints=0)
    save_particle_status(particle_status)
    online_particle_updates = {'original': 0, 'candidate': 0}
    rho_audit = OnlineRhoAudit(cp, incident_hist[0], coarse_steps=steps, timefactor=F)
    rho_sources = dict(P55CX_reference_seal_sha256=CX_SEAL_SHA256, P55CX_diagnostic_sha256=CX_DIAGNOSTIC_SHA256,
                       P55CV_reference_seal_sha256=CV_SEAL_SHA256)

    def save_rho_progress(**extra):
        state = {**rho_audit.report(), **rho_sources, **extra}
        save_rho_status(state)
        return state

    def stop_rho(n, tick, error):
        status = 'P55CY_PARTICLE_RHO_SUPPORT_ONLINE_GUARD_STOPPED'
        save_rho_progress(status=status, all_pass=False, coarse_step=n, TF4_tick=tick, error=str(error))
        raise InteropStopped(status) from error

    save_rho_progress()

    def particle_query(tick, ids, support, events=None, *, use_candidate=False, rho_source_ids=None,
                       reduction_launches=None, rho_launches=None, native_only=False):
        kernel = (masked_staggered_current_support_reduce_v61 if use_candidate
                  else masked_staggered_current_atomic_exact_support_v61)
        rho_kernel = (masked_rho_only_exact_zero_v61 if rho_source_ids is None
                      else masked_rho_only_exact_support_v61)
        return query(incident_hist, crop, crop, tick, native, indices=ids, events=events,
                     masked_native_kernel=kernel, masked_center_kernel=rho_kernel,
                     masked_native_support=support,
                     masked_native_reduction=(particle_j_blocks, PARTICLE_J_THREADS) if use_candidate else None,
                     reduction_launches=reduction_launches, rho_source_ids=rho_source_ids,
                     rho_launches=rho_launches, native_only=native_only)

    owner = DeviceSurfaceHistory(cp, surface, dt, F, steps + 2, mapper, surface_charge.axial_area_m)
    if owner.history_len != length or len(owner.source_indices_host) != 9218:
        raise RuntimeError('Scattered history capacity or fixed surface support mismatch')
    scatter_hist = owner.history
    probe_index = cp.zeros(1, dtype=cp.int32)
    guard(cp)

    feedback_events, probe_events, local_events, publication_events, pipeline_events = [], [], [], [], []
    particle_events, particle_direct_split_events, face_split_events = [], [], []
    publication_wall = 0.
    pipeline_host = np.empty(steps, dtype=np.float64)
    max_boundary = cp.zeros((), dtype=cp.float64)
    max_field = cp.zeros((), dtype=cp.float64)
    incident_finite = cp.ones((), dtype=cp.bool_)

    def verify_center_current(step, phase, rho_tick=None):
        counts = [int(cp.count_nonzero(values).item()) for values in incident_hist[1:]]
        row = dict(step=step, phase=phase, all_exact_zero=all(value == 0 for value in counts),
                   nonzero_counts_Jx_Jy_Jz=counts, history_shape=list(incident_hist[0].shape))
        if rho_tick is not None:
            row['nonzero_rho_count'] = int(cp.count_nonzero(incident_hist[0][:rho_tick + 1]).item())
        center_current_audits.append(row)
        if not row['all_exact_zero']:
            interop_status['status'] = 'P55CT_CENTER_CURRENT_NOT_ZERO'
        elif rho_tick is not None and row['nonzero_rho_count'] == 0:
            interop_status['status'] = 'P55CT_CENTER_RHO_REFERENCE_UNRESOLVED'
        save_interop_status(interop_status)
        if (not row['all_exact_zero'] or
                (rho_tick is not None and row['nonzero_rho_count'] == 0)):
            stop_interop(interop_status['status'])

    def compact_query(obs, tick, indices, *, reduced=False):
        launch = launch_compact_reduce if reduced else launch_compact
        return launch(scatter_hist, surface, obs, tick, dtf, owner.source_indices, indices)

    def timed_scatter(obs, tick, indices, events, *, reduced=False):
        start = cuda_event(cp)
        result = compact_query(obs, tick, indices, reduced=reduced)
        events.append((start, cuda_event(cp)))
        return result

    def advance_loc(k, tick):
        nonlocal max_boundary, max_field, incident_finite
        if k != len(local_events) or tick != k * (F // 2):
            raise RuntimeError('Local update did not follow the original half-step clock')
        boundary_only = k % 2 == 1 or k == 2 * steps
        source_ready_tick = solver.last_tick
        if source_ready_tick != F * ((k + 1) // 2) or rho_audit.tracker.last_tick != source_ready_tick:
            raise InteropStopped('P55DA_SHARED_RHO_CLOCK_MISMATCH')
        source_ids = rho_audit.tracker.ids

        try:
            use_face_support = k >= ACTIVATION_LOCAL_STEP
            used_ids = source_ids if use_face_support else None
            if k == ACTIVATION_LOCAL_STEP:
                print('P55DB retains P55DA six-face rho support activation at zero-based local update', k, flush=True)
            events = []
            receipts = [[] for _ in specs]
            rho_dispatches = []
            start = cuda_event(cp)
            with face_adapter.batch():
                exc = cp.concatenate([
                    face_query(obs, tick, boundary_only, events, face_adapter, launched,
                               face_source_ids=used_ids, rho_dispatches=rho_dispatches)
                    for obs, launched in zip(specs, receipts)
                ])
            queried = cuda_event(cp)
            widths = [int(src.size) for src in support_owner.indices]
            expected_native = [v - 1 for v in expected_launches_by_face(widths, boundary_only)]
            source_count = len(used_ids) if used_ids is not None else nodes
            expected_pairs = [int(np.prod(obs['shape'])) * source_count for obs in specs]
            expected_blocks = [(v + 31) // 32 for v in expected_pairs]
            expected = [int(blocks > 0) + native for blocks, native in zip(expected_blocks, expected_native)]
            observed = [len(r) for r in receipts]
            if (observed != expected or len(rho_dispatches) != len(specs)
                    or any(ids is not used_ids or pairs != expected_pairs[i] or blocks != expected_blocks[i]
                           for i, (ids, pairs, blocks) in enumerate(rho_dispatches))):
                raise InteropIneligible(f'Incomplete six-face kernel coverage at update {k}')
            face_early_launch_counts[k] = observed
            face_rho_support_pairs[k] = [row[1] for row in rho_dispatches]
            face_rho_support_blocks[k] = [row[2] for row in rho_dispatches]
            face_rho_support_source_ready_ticks[k] = source_ready_tick
            online_face_rho_updates['candidate' if use_face_support else 'original'] += 1
            online_face_updates['candidate'] += 1
        except InteropIneligible as exc:
            status = 'P55DA_ONLINE_FACE_SUPPORT_GUARD_STOPPED'
            face_status.update(status=status, reason=str(exc), adapter_at_stop=face_adapter.snapshot())
            save_face_status(face_status)
            raise InteropStopped(status) from exc
        face_split_events.append(events)
        local.step()
        stepped = cuda_event(cp)
        residual = surface_charge.extractor.apply_boundary(local.fields, exc)
        bounded = cuda_event(cp)
        odd = k % 2 == 1
        if odd:
            surface_charge.finalize(k, local.fields)
        elif k < 2 * steps:
            surface_charge.capture(k, local.fields, exc)
        extracted = cuda_event(cp)
        max_boundary = cp.maximum(max_boundary, residual)
        for field in local.fields:
            max_field = cp.maximum(max_field, cp.max(cp.abs(field)))
        incident_finite = cp.logical_and(incident_finite, cp.all(cp.isfinite(exc)))
        checked = cuda_event(cp)
        local_events.append((start, queried, stepped, bounded, extracted, checked))
        if odd:
            return checked
        return None

    rho_refresh_events = []
    time_s = np.arange(steps + 1) * cfg['dt_s']
    fields = np.zeros((steps + 1, 1, 6))
    incident = np.zeros_like(fields)
    scattered = np.zeros_like(fields)
    momentum = np.zeros((steps, 2, 3))
    push_scatter_peak = np.zeros(steps)
    live_nodes = np.zeros(steps, dtype=np.int64)
    j_reduce_blocks = np.zeros(steps, dtype=np.int64)
    j_reduce_enabled = np.zeros(steps, dtype=np.bool_)
    support_counts = np.empty((steps + 1, 3), dtype=np.int64)
    support_update_wall_s = np.empty(steps + 1)
    read = cp.zeros(nodes, dtype=cp.int32)
    bad = cp.zeros(1, dtype=cp.int32)
    push = cp.zeros((nodes, 6), dtype=cp.float64)
    min_margin, max_speed = float('inf'), 0.
    probe_wall = 0.
    finalized_count = 0
    sampled_steps = {min(16, steps - 1), steps // 2, steps - 1}
    masks = {}
    sampled_positions = {}
    cp.cuda.Stream.null.synchronize()
    verify_center_current(0, 'pre_first_query')
    loop_started = perf_counter()
    for n, t in enumerate(time_s):
        tick = F * n
        guard(cp)
        if solver.last_tick != tick:
            raise RuntimeError('Volume source clock does not reach the required observation tick')
        if support_owner.last_tick != (tick - F if n else -1):
            raise RuntimeError('Native support clock did not cover the previous TF4 group')
        ids_by_axis = support_owner.refresh(solver.last_tick)
        support_counts[n] = [ids.size for ids in ids_by_axis]
        support_update_wall_s[n] = support_owner.last_update_wall_s
        # The written centered history is ready here for both local updates
        # and the later particle query. All three consumers share one list.
        try:
            refresh_begin = cuda_event(cp)
            rho_source_ids = rho_audit.refresh(n, solver.last_tick)
            rho_refresh_events.append((refresh_begin, cuda_event(cp)))
            checked_rho_support = rho_audit.audit_if_due(n, solver.last_tick)
        except (ValueError, RuntimeError) as exc:
            stop_rho(n, tick, exc)
        if checked_rho_support is not None:
            save_rho_progress()
            print('P55DB shared rho support', n, 'kept', checked_rho_support['support_count'], '/', nodes,
                  'compact particle query', rho_source_ids is not None, flush=True)
        if n == 0:
            initial_support_audit = support_owner.audit(solver.last_tick)
            interop_status['initial_support_audit'] = initial_support_audit
            if not initial_support_audit['all_pass']:
                interop_status['status'] = 'P55CT_RETAINED_FACE_SUPPORT_AUDIT_FAIL'
                save_interop_status(interop_status)
                raise RuntimeError(interop_status['status'])
            advance_loc(0, 0)
        else:
            # At the half step immediately before n, an even local source at
            # old time n-1 becomes final. Publish just that source to TF4.
            all_fields_ready = advance_loc(2*n - 1, tick - F//2)
            mapping_started = perf_counter()
            try:
                metrics, copy = owner.publish(surface_charge.publication)
            except SurfaceAuditFailure as exc:
                raise SurfaceAuditFailure(f'P55DI surface frame {n-1}: {exc}') from exc
            surface_charge.record(metrics)
            pipeline_events.append((all_fields_ready, cuda_event(cp)))
            publication_events.append(copy)
            pipeline_host[n-1] = perf_counter() - mapping_started
            publication_wall += pipeline_host[n-1]
            finalized_count += 1
            advance_loc(2*n, tick)
        if owner.fine_tick != tick + 1:
            raise RuntimeError('Scattered history owner clock mismatch')

        p0 = perf_counter()
        f_inc = cp.asnumpy(query(incident_hist, crop, probe, tick, native))
        f_scat = cp.asnumpy(timed_scatter(probe, tick, probe_index, probe_events))
        probe_wall += perf_counter() - p0
        incident[n], scattered[n], fields[n] = f_inc, f_scat, f_inc + f_scat
        if n == steps:
            break

        ids = live_mask(cp, cic, pic, read, bad, count)
        live_nodes[n] = len(ids)
        if n in sampled_steps:
            masks[n] = cp.asnumpy(ids)
            sampled_positions[n] = {s: cp.asnumpy(pic.pos[s]) for s in range(2)}
        if n == 192:
            verify_center_current(n, 'early_gate', rho_tick=tick)

        use_reduction = n >= ACTIVATION_COARSE_STEP
        launches = [] if use_reduction else None
        rho_launches = []
        direct_begin = cuda_event(cp)
        direct = particle_query(tick, ids, ids_by_axis, particle_direct_split_events,
                                use_candidate=use_reduction, rho_source_ids=rho_source_ids,
                                reduction_launches=launches, rho_launches=rho_launches)
        direct_end = cuda_event(cp)
        try:
            if (len(rho_launches) != 1 or rho_launches[0][0] is not ids
                    or rho_launches[0][1] is not rho_source_ids):
                raise RuntimeError('The query did not use the supplied global CIC IDs and exact rho source list')
            _, _, pairs, blocks = rho_launches[0]
            rho_audit.record_query(n, ids, rho_source_ids, pairs=pairs, blocks=blocks)
        except (ValueError, RuntimeError) as exc:
            stop_rho(n, tick, exc)
        if use_reduction:
            expected_blocks = len(ids) * sum(
                (len(support) + PARTICLE_J_THREADS - 1) // PARTICLE_J_THREADS for support in ids_by_axis)
            if len(launches) != 1 or expected_blocks <= 0 or launches[0] != expected_blocks:
                status = 'P55DB_PARTICLE_J_ONLINE_COVERAGE_FAIL'
                save_particle_status({**particle_status, 'status': status,
                                      'failure_coarse_step_zero_based': n,
                                      'expected_blocks': expected_blocks, 'observed_launches': launches})
                raise InteropStopped(status)
            j_reduce_blocks[n] = launches[0]
            j_reduce_enabled[n] = True
        online_particle_updates['candidate' if use_reduction else 'original'] += 1
        feedback_ids = ids.astype(cp.int32)
        feedback = timed_scatter(crop, tick, feedback_ids, feedback_events, reduced=True)
        peak = float(cp.max(cp.abs(feedback)).item())
        if not np.isfinite(peak) or not bool(cp.all(cp.isfinite(direct)).item()):
            raise RuntimeError('Nonfinite actual sparse PIC push field before Boris')
        push_scatter_peak[n] = peak
        delta = direct + feedback
        delta[:, :3] *= E0
        delta[:, 3:] *= E0 / C
        push.fill(0)
        push[ids] = delta
        # Apply the original body force before the unchanged Boris interpolation.
        push[:, 2] += drive(cfg, t)
        boris_begin = cuda_event(cp)
        pic.proceed_one_step(*(cp.ascontiguousarray(push[:, i]) for i in range(6)), dx, dx, dx, *crop['shape'], 1)
        boris_end = cuda_event(cp)
        advanced = [pic.pos[s] / L for s in range(2)]
        for s, coordinates in enumerate(advanced):
            margin = float(cp.minimum(cp.min(coordinates - lo), cp.min(hi - coordinates)).item())
            if len(coordinates) != count or not np.isfinite(margin) or margin <= hs:
                raise RuntimeError('A particle left the original deposited cloud or its one-cell guard')
            min_margin = min(min_margin, margin)
            max_speed = max(max_speed, float(cp.max(cp.linalg.norm(pic.velocity[s], axis=1)).item() / C))
            momentum[n, s] = cp.asnumpy(cp.sum(pic.u[s], axis=0)) * masses_si[s]
        if n == INTEROP_ACTIVATION_STEP:
            interop_status.update(status='P55CT_ARCHIVED_AB_APPLIED',
                                  online_adapter_before_activation=adapter.report())
            save_interop_status(interop_status)
            active_deposit = adapter

        deposit_begin = cuda_event(cp)
        _, _, _, _, rho = H.split_and_deposit(
            active_deposit, cp, [solver], positions, advanced, normalized_q, crop, dtf, F, tick, rho, audit)
        deposit_end = cuda_event(cp)
        particle_events.append(((direct_begin, direct_end), (boris_begin, boris_end), (deposit_begin, deposit_end)))
        positions = advanced
        if (n + 1) % 25 == 0:
            print('P55DI Jefi', n + 1, '/', steps, 'CIC read nodes', len(ids), '/', nodes,
                  'continuity', audit.worst_gate, flush=True)
    cp.cuda.Stream.null.synchronize()
    loop_wall = perf_counter() - loop_started
    face_adapter.release_completed()
    face_final = face_adapter.snapshot()
    half_k_times, half_k_report = surface_charge.half_k.finish()
    half_k_report.update(P55DB_reference_seal_sha256=db_seal_sha256, P55DD_reference_seal_sha256=dd_seal_sha256)
    face_support_status.update(
        status='P55DA_ONLINE_FACE_RHO_SUPPORT_COMPLETE',
        activation_local_step_zero_based=ACTIVATION_LOCAL_STEP,
        online_original_face_updates=online_face_rho_updates['original'],
        online_candidate_face_updates=online_face_rho_updates['candidate'],
        online_original_face_queries=len(specs) * online_face_rho_updates['original'],
        online_candidate_face_queries=len(specs) * online_face_rho_updates['candidate'],
        online_candidate_rho_launches=int(np.count_nonzero(face_rho_support_blocks[ACTIVATION_LOCAL_STEP:])),
        online_fallback_launches=0, source_threads=32,
        candidate_pairs_total=int(face_rho_support_pairs[ACTIVATION_LOCAL_STEP:].sum()),
        candidate_full_pairs_total=(online_face_rho_updates['candidate'] * nodes
                                    * sum(int(np.prod(obs['shape'])) for obs in specs)),
    )
    save_face_support_status(face_support_status)
    face_status.update(status='P55DA_ONLINE_FACE_INTEROP_COMPLETE',
                       online_original_face_updates=online_face_updates['original'],
                       online_candidate_face_updates=online_face_updates['candidate'],
                       online_original_face_queries=len(specs) * online_face_updates['original'],
                       online_candidate_face_queries=len(specs) * online_face_updates['candidate'],
                       online_fallback_launches=face_final['fallback_launches'],
                       online_adapter_final=face_final)
    save_face_status(face_status)
    verify_center_current(steps, 'after_last_query')
    native_support_timing = support_owner.report()
    final_support_audit = support_owner.audit(solver.last_tick)
    interop_status['final_support_audit'] = final_support_audit
    if not final_support_audit['all_pass']:
        interop_status['status'] = 'P55CT_RETAINED_FACE_SUPPORT_AUDIT_FAIL'
        save_interop_status(interop_status)
        raise RuntimeError(interop_status['status'])
    native_support_timing.update(initial_audit=initial_support_audit, final_audit=final_support_audit,
                                 full_coarse_step_support_counts_saved=True)
    if (native_support_timing['updates'] != steps + 1
            or native_support_timing['last_tick'] != F * steps
            or not np.isfinite(support_update_wall_s).all()
            or np.any(support_update_wall_s < 0.)
            or np.any(support_counts[1:] < support_counts[:-1])):
        raise RuntimeError('Incomplete native support coverage or maintenance timing')
    contract = dict(tol=audit.tol, history_tol=audit.history_tol,
                    roundoff_factor=audit.roundoff_factor, eps=audit.eps,
                    samples=audit.samples, expected_fine_checks=F * steps)
    interop_status.update(online_adapter_final=adapter.report(),
                          baseline_coarse_pushes=INTEROP_ACTIVATION_STEP,
                          candidate_coarse_pushes=steps - INTEROP_ACTIVATION_STEP,
                          candidate_fine_ticks=(steps - INTEROP_ACTIVATION_STEP) * F)
    if (interop_status['online_adapter_final']['fallback_launches'] !=
            interop_status['online_adapter_before_activation']['fallback_launches']):
        stop_interop('P55CT_ONLINE_STREAM_PROOF_FALLBACK')
    feedback_event_s = np.array([cp.cuda.get_elapsed_time(*pair) / 1000 for pair in feedback_events])
    probe_event_s = np.array([cp.cuda.get_elapsed_time(*pair) / 1000 for pair in probe_events])
    local_event_s = np.array([[cp.cuda.get_elapsed_time(start, stop) / 1000
                               for start, stop in zip(events[:-1], events[1:])] for events in local_events])
    publication_event_s = np.array([cp.cuda.get_elapsed_time(*pair) / 1000 for pair in publication_events])
    pipeline_event_s = np.array([cp.cuda.get_elapsed_time(*pair) / 1000 for pair in pipeline_events])
    particle_event_s = np.asarray([[cp.cuda.get_elapsed_time(*pair) / 1000 for pair in row] for row in particle_events])
    particle_split_s = np.asarray([[cp.cuda.get_elapsed_time(start, mid) / 1000,
                                    cp.cuda.get_elapsed_time(mid, end) / 1000]
                                   for start, mid, end in particle_direct_split_events])
    face_split_s = np.asarray([[sum(cp.cuda.get_elapsed_time(start, mid) for start, mid, _ in group) / 1000,
                                sum(cp.cuda.get_elapsed_time(mid, end) for _, mid, end in group) / 1000]
                               for group in face_split_events])
    if (feedback_event_s.shape != (steps,) or probe_event_s.shape != (steps + 1,)
            or local_event_s.shape != (2 * steps + 1, len(LOCAL_STAGE_COLUMNS))
            or publication_event_s.shape != (steps,)
            or pipeline_event_s.shape != (steps,)
            or particle_event_s.shape != (steps, 3)
            or particle_split_s.shape != (steps, 2)
            or face_split_s.shape != (2 * steps + 1, 2)
            or any(len(group) != 6 for group in face_split_events)
            or any(not np.isfinite(a).all() or np.any(a < 0) for a in (
                feedback_event_s, probe_event_s, local_event_s, publication_event_s,
                pipeline_event_s, pipeline_host, particle_event_s, particle_split_s, face_split_s))):
        raise RuntimeError('Invalid or incomplete default-stream event timing')

    a = audit.report()
    if a['samples'] != steps * F or not a['exact_CIC_face_continuity_pass'] or not a['rho_history_roundoff_consistency_pass']:
        raise RuntimeError('V032 continuity or history roundoff gate failed: ' + str(a))
    local_diagnostics = dict(
        steps_advanced=len(local_events), emission_latency_coarse_steps=1,
        direct_incident_lookahead_steps=0, max_boundary_relative_residual=float(max_boundary.item()),
        max_abs_field=float(max_field.item()), all_incident_samples_finite=bool(incident_finite.item()),
        **surface_charge.extractor.flux_audit(),
    )
    if finalized_count != steps or local_diagnostics['steps_advanced'] != 2*steps + 1:
        raise RuntimeError('Incomplete local half-step or old-clock source coverage')
    if (not local_diagnostics['all_incident_samples_finite']
            or not np.isfinite(local_diagnostics['max_boundary_relative_residual'])
            or not np.isfinite(local_diagnostics['max_abs_field'])):
        raise RuntimeError('Nonfinite PEC input, boundary residual or local Yee field')
    if (surface_charge.count != steps or surface_charge.captured is not None
            or not all(np.isfinite(v).all() for v in (
                surface_charge.charge_C, surface_charge.pz_C_m, surface_charge.integral_Kz_A_m))):
        raise RuntimeError('Incomplete or nonfinite closed Yee surface diagnostics')
    if not (np.isfinite(fields).all() and np.isfinite(momentum).all() and max_speed < 1.):
        raise RuntimeError('Nonfinite / superluminal closed-loop state')
    nonzero_feedback = np.flatnonzero(push_scatter_peak > 0)
    if steps >= 300 and not len(nonzero_feedback):
        raise RuntimeError('No nonzero PEC feedback in the full timed trajectory')
    first_feedback = int(nonzero_feedback[0]) if len(nonzero_feedback) else None

    v0 = perf_counter()
    spacing = (pic.dx, pic.dy, pic.dz)
    left = (pic.left_bound_x, pic.left_bound_y, pic.left_bound_z)
    for n, p in sampled_positions.items():
        mask, _ = cic.union_cpu_species(p, crop['shape'], spacing, left, count)
        if not np.array_equal(np.flatnonzero(mask), masks[n]):
            raise RuntimeError(f'Independent all-particle CPU/GPU live CIC mask differs at step {n}')

    def validation_query(hist, spec, obs, tick, faces, indices=None):
        if hist is scatter_hist:
            return compact_query(obs, tick, None if indices is None else indices.astype(cp.int32),
                                 reduced=indices is not None)
        if indices is None:
            return query(hist, spec, obs, tick, faces)
        # The end-of-run union is a superset of each audited earlier prefix.
        # Final exact support is a safe superset of each previously written prefix.
        return particle_query(tick, indices, support_owner.indices,
                              use_candidate=tick >= F * ACTIVATION_COARSE_STEP,
                              rho_source_ids=rho_audit.tracker.ids if tick >= F * rho_audit.activation else None)

    parity = check_sparse_fields(cp, validation_query, (crop, surface), (incident_hist, scatter_hist), native, masks, F)
    guard(cp)
    validation_wall = perf_counter() - v0
    particle_status.update(
        status='P55DB_ONLINE_PARTICLE_J_EARLY_COMPLETE',
        activation_coarse_step_zero_based=ACTIVATION_COARSE_STEP,
        online_original_particle_queries=online_particle_updates['original'],
        online_candidate_particle_queries=online_particle_updates['candidate'],
        online_candidate_kernel_launches=int(np.count_nonzero(j_reduce_blocks)),
        online_fallback_launches=0, reduction_threads=PARTICLE_J_THREADS,
        candidate_blocks_total=int(j_reduce_blocks.sum()),
    )
    save_particle_status(particle_status)
    rho_status = save_rho_progress()
    if not rho_status['all_pass']:
        raise InteropStopped(rho_status['status'])
    rho_refresh_s = np.asarray([cp.cuda.get_elapsed_time(*pair) / 1000 for pair in rho_refresh_events])
    if rho_refresh_s.shape != (steps + 1,) or not np.isfinite(rho_refresh_s).all() or np.any(rho_refresh_s < 0.):
        raise RuntimeError('Incomplete online rho timing events')
    field_units = np.array([E0] * 3 + [E0 / C] * 3)
    arrays = dict(steps=np.arange(steps + 1), field_t_s=time_s,
                  momentum_t_s=(np.arange(steps) + .5) * cfg['dt_s'], point_m=points,
                  fields_SI=fields * field_units, incident_SI=incident * field_units,
                  scattered_SI=scattered * field_units, momentum_kg_m_s=momentum,
                  counts=np.full((steps + 1, 2), count, dtype=np.int64),
                  max_scatter_push_norm=push_scatter_peak, live_CIC_nodes=live_nodes,
                  surface_source_t_s=time_s[:-1], surface_net_charge_C=surface_charge.charge_C,
                  surface_net_charge_columns=np.asarray(SURFACE_CHARGE_COLUMNS),
                  surface_centered_pz_C_m=surface_charge.pz_C_m,
                  surface_integral_Kz_A_m=surface_charge.integral_Kz_A_m,
                  local_GPU_stage_CUDA_event_s=local_event_s,
                  local_GPU_stage_columns=np.asarray(LOCAL_STAGE_COLUMNS),
                  half_K_sampling_CUDA_event_s=half_k_times,
                  surface_publication_D2H_CUDA_event_s=publication_event_s,
                  surface_pipeline_CUDA_event_s=pipeline_event_s, surface_pipeline_host_wall_s=pipeline_host,
                  mapper_defects=surface_charge.mapper_defects, surface_transfer_gate_ratio=surface_charge.transfer_gate,
                  native_support_counts_Jx_Jy_Jz=support_counts,
                  native_support_update_wall_s=support_update_wall_s,
                  face_incident_split_CUDA_event_s=face_split_s,
                  face_incident_split_columns=np.asarray(('center_rho', 'native_face_J')),
                  face_early_launch_counts=face_early_launch_counts,
                  face_rho_support_pairs=face_rho_support_pairs,
                  face_rho_support_blocks=face_rho_support_blocks,
                  face_rho_support_source_ready_ticks=face_rho_support_source_ready_ticks,
                  particle_stage_CUDA_event_s=particle_event_s,
                  particle_stage_columns=np.asarray(('CIC_node_incident', 'Boris_with_field_packing',
                                                     'V032_with_continuity_audit')),
                  particle_direct_split_CUDA_event_s=particle_split_s,
                  particle_direct_split_columns=np.asarray(('center_rho', 'native_face_J')),
                  particle_J_reduction_blocks=j_reduce_blocks,
                  particle_J_reduce_candidate_enabled=j_reduce_enabled,
                  particle_rho_support_refresh_CUDA_event_s=rho_refresh_s,
                  **rho_audit.arrays(),
                  compact_feedback_CUDA_event_s=feedback_event_s, compact_probe_CUDA_event_s=probe_event_s)
    compact_history = owner.report()
    if compact_history['published_finalized_frames'] != steps:
        raise RuntimeError('Incomplete compact TF4 publication')
    scatter_timing = dict(feedback_query_calls=steps, probe_query_calls=steps + 1,
                          feedback_CUDA_event_sum_s=float(feedback_event_s.sum()),
                          probe_CUDA_event_sum_s=float(probe_event_s.sum()),
                          feedback_CUDA_event_median_after_first_s=(float(np.median(feedback_event_s[1:]))
                                                                   if steps > 1 else None),
                          probe_CUDA_event_median_after_first_s=float(np.median(probe_event_s[1:])),
                          nonzero_feedback_CUDA_event_median_s=(float(np.median(feedback_event_s[nonzero_feedback]))
                                                                if len(nonzero_feedback) else None),
                          scope='Ordered default-stream query events; initial JIT/host enqueue gaps can appear; wall stages are not additive.')
    local_timing = dict(
        device_stages={name: dict(
            sum_CUDA_event_s=float(local_event_s[:, i].sum()),
            first_tick_CUDA_event_s=float(local_event_s[0, i]),
            median_CUDA_event_s_after_tick_0=float(np.median(local_event_s[1:, i])),
        ) for i, name in enumerate(LOCAL_STAGE_COLUMNS)},
        surface_publication_D2H_CUDA_event_sum_s=float(publication_event_s.sum()),
        surface_publication_D2H_bytes=compact_history['scalar_D2H_bytes'],
        surface_publication_D2H_calls=steps,
        surface_publication_wait_and_audit_wall_s=publication_wall,
        device_mapper_and_TF4_pipeline_CUDA_event_sum_s=float(pipeline_event_s.sum()),
        cpu_mapper_and_diagnostics_wall_s=0.,
        full_six_face_incident_D2H_bytes=0,
        scope=('Default-stream event intervals can include JIT and enqueue gaps. The pipeline host interval '
               'includes the scalar audit wait and TF4 write enqueue. Wall and event stages are not additive.'),
    )
    particle_timing = dict(
        labels=('CIC_node_incident', 'Boris_with_field_packing', 'V032_with_continuity_audit'),
        sum_CUDA_event_s=particle_event_s.sum(axis=0).tolist(),
        median_after_first_CUDA_event_s=np.median(particle_event_s[1:], axis=0).tolist(),
        direct_query_split_labels=('center_rho', 'native_face_J'),
        direct_query_split_sum_CUDA_event_s=particle_split_s.sum(axis=0).tolist(),
        direct_query_split_median_after_first_CUDA_event_s=np.median(particle_split_s[1:], axis=0).tolist(),
        scope='Default-stream intervals include CPU audit and enqueue gaps. The short same-state A/B is outside these intervals.',
    )
    face_incident_split_timing = dict(labels=('center_rho', 'native_face_J'),
                                      sum_CUDA_event_s=face_split_s.sum(axis=0).tolist(),
                                      median_after_first_CUDA_event_s=np.median(face_split_s[1:], axis=0).tolist(),
                                      scope='Same default stream. Start, middle and final center-current checks excluded.')
    full_native_s = face_split_s[:-1:2, 1]
    boundary_native_s = np.r_[face_split_s[1::2, 1], face_split_s[-1, 1]]
    full_surface_native_stage_timing = dict(
        count_full_surface=len(full_native_s), count_boundary_only=len(boundary_native_s),
        full_surface_native_CUDA_event_sum_s=float(full_native_s.sum()),
        boundary_only_native_CUDA_event_sum_s=float(boundary_native_s.sum()),
        full_surface_native_median_after_tick_0_CUDA_event_s=float(np.median(full_native_s[1:])),
        boundary_only_native_median_CUDA_event_s=float(np.median(boundary_native_s)),
        scope='Native timing includes the block reduction and global partial writeback in one CUDA kernel.',
    )
    report = dict(continuity=a, min_source_margin_norm=min_margin, max_particle_speed_over_c=max_speed,
                  timed_loop_wall_s=loop_wall, timed_probe_work_s=probe_wall, validation_wall_s=validation_wall,
                  timed_loop_scope=('First local update through final probe on the original clock. '
                                    'Fused kernel setup/compile is before this loop. The loop includes '
                                    'first live calls and V032 diagnostics. Uses sealed prior A/B.'),
                  local_geometry=geom_record, local_diagnostics=local_diagnostics,
                  local_h_norm=cfg['local_h_norm'] / 2, local_dt_s=cfg['dt_s']/2,
                  published_original_clock_surface_frames=finalized_count, history_slots=length,
                  source_volume_shape=list(crop['shape']), surface_box_shape=list(surface['shape']),
                  mapper_max_defects=surface_charge.mapper_defects.max(axis=0).tolist(), causal_distances=distance,
                  nonzero_feedback_boris_steps=int(len(nonzero_feedback)),
                  first_nonzero_feedback_step_zero_based=first_feedback,
                  first_nonzero_feedback_t_s=None if first_feedback is None else float(time_s[first_feedback]),
                  surface_sigma_rule='Single-layer closed Yee scattered flux remapped to original wall rows, plus original incident normal E on its trapezoid measure',
                  surface_sigma_replaced_in_online_feedback=True,
                  surface_K_rule='Original finalized magnetic half-step extraction operator; K evolves with the new online trajectory',
                  surface_legacy_sigma_scope='Original extraction evaluated on this run, scalar diagnostics only',
                  surface_dipole_column_order=['old_total', 'new_total'],
                  max_scatter_push_norm=float(push_scatter_peak.max()), all_particles=count * 2,
                  original_push_grid_nodes=nodes, live_nodes_min=int(live_nodes.min()), live_nodes_max=int(live_nodes.max()),
                  live_nodes_mean=float(live_nodes.mean()), actual_sparse_push_all_steps=True,
                  full_push_parity_checks_outside_loop=parity, sparse_source_sha256=V036_SPARSE_FILES,
                  new_observer_count=len(points), production_modules_modified=False,
                  local_GPU_stage_timing=local_timing, scatter_history_compact=compact_history,
                  scatter_stage_timing=scatter_timing, v032_interop=interop_status,
                  face_interop=face_status, particle_j_reduce=particle_status, continuity_contract=contract,
                  face_rho_support=face_support_status,
                  online_half_k=half_k_report,
                  particle_rho_support=rho_status,
                  center_current_zero_audits=center_current_audits, original_v032_source_sha256=SOURCE_SHA256,
                  full_surface_native_stage_timing=full_surface_native_stage_timing,
                  native_support_timing=native_support_timing,
                  face_incident_split_timing=face_incident_split_timing,
                  particle_stage_timing=particle_timing)
    interop_status.update(status='P55CT_ONLINE_INTEROP_COMPLETE', continuity_contract=contract)
    save_interop_status(interop_status)
    return arrays, report

