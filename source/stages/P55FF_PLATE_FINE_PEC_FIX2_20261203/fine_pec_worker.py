"""P55ET PEC advancement with the frozen P55FE 60-cubed source and gather."""

from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


OBS = "FINE_PEC_OBSERVABLES.npz"
AUDIT = "FINE_PEC_AUDIT.json"
STEPS = 778
FACTOR = 4
SLOTS = FACTOR*(STEPS+2)+8
SHAPE = (60, 60, 60)
SHELL_POINTS = 6146
MAPPER_PLAN_SHA = "9f69fd3ac5e13db20bacb53d0043bdef41f660299110f5f0409b8a344f60513d"
SHELL_INDEX_SHA = "5e94dc27d05a4a43a2a574ba115f8a766d28ed94382f57975a7cfc67b85cf718"
VOLUME_BYTES = (4*60**3+3*61*60**2)*SLOTS*8
SHELL_BYTES = 4*SHELL_POINTS*SLOTS*8
STARTUP_BYTES = VOLUME_BYTES+SHELL_BYTES+(2<<30)
FE_DIR = "P55FE_PLATE_FINE_FREE_FIX1_20261203"
FE_WORKER_SHA = "3f96f62c2e648fd93089a5cafedc287b316c44562b6dda397584b500d6f53dc0"
ET_DIR = "P55ET_PLATE_G4_WARPX_20261202"
ET_GEOM_SHA = "589809b27fd47ec1e5a52d7a9c6243a374ca85df0791667cde77c13bb4d675af"
# P55EC.install_paths order, inherited by P55ET. All imported source modules
# are from these registered packages, rather than their earlier namesakes.
PARENTS = {
    "BP": ("P55BP_D072_INCIDENT_20261120", "b84238632004a4f72bc85307a3835c06c0c475a1b46f0449e13e9f9cabe8faa4"),
    "DI": ("P55DI_GPU_MAPPER_20261125", "ea1096a3c50506b23c3e9349fb813e2e49ee8f3cf0aece1fe1532683dc34356b"),
    "DG": ("P55DG_SIGMA_GATE_FIX2_20261125", "4135dbc31a42edd151261204999e65e077585e81c7347c01224ff77ca05f210c"),
    "DS": ("P55DS_B2_NATURAL_CLOCK_20261127", "8629d5a9de4fdec14581c435346bfe86fb649d3ad7675243023f5e7f52d8a39d"),
    "EA": ("P55EA_B2_ALL_FACE_QUADRATURE_20261129", "e43314fa4f632c14d4048ea2ccabd9936c842a2dcba0e187647b2d550cc2c1a5"),
    "DZ": ("P55DZ_A_FACE_QUADRATURE_20261129", "1ecfdb1aa817e2f0e515307d0a37828c864a0e14563bc828ecf56e6051866342"),
    "AY": ("P55AY_REALCLOUD_B2_V032_20261118", "69e1c237e2241ae2340b99c26b141e0012c8b98f1d5252c322590dcdda372820"),
}
WALL_ODD_STEPS = (1, 16, 32, 64, 256, 599, 720)
WALL_EVEN_STEPS = (0, 16, 64, 256, 599, 720, 778)


class QualityError(ValueError):
    pass


def _load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported audit value {type(value).__name__}")


def verify_pec_sources(base, fe_dir):
    """Check the reused Python sources and local-FDTD pins without CUDA."""
    base, fe_dir = Path(base).resolve(), Path(fe_dir).resolve()
    review = base/"P54_V9_REVIEW_20261021"
    hashes = {}

    def verify(path, expected):
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Frozen thin-plate PEC source differs: {path}")
        hashes[str(path)] = digest

    fe_path = fe_dir/"fine_free_worker.py"
    verify(fe_path, FE_WORKER_SHA)
    fine = _load("p55ff_fine_free_adapter", fe_path)
    for _, path, expected in fine.verified_helper_paths(base):
        hashes[str(path)] = expected
    verify(review/ET_DIR/"plate_geom.py", ET_GEOM_SHA)
    for package, expected in PARENTS.values():
        folder = review/package
        manifest = folder/"MANIFEST.json"
        verify(manifest, expected)
        for name, item in json.loads(manifest.read_bytes())["files"].items():
            if name.endswith(".py") or name == "FROZEN_SOURCES.json":
                verify(folder/name, item["sha256"] if isinstance(item, dict) else item)

    scope = review/PARENTS["BP"][0]/"FROZEN_SOURCES.json"
    for recorded, expected in json.loads(scope.read_bytes()).items():
        relative = Path(recorded.split("/data_generation/", 1)[1])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid path in the frozen local-FDTD manifest")
        path = (base.joinpath(*relative.parts[1:])
                if relative.parts[0] == "V036_farfield_distance_observation_scaling_V2"
                else base.parent/relative)
        verify(path, expected)
    return hashes


def _install_pec_modules(base):
    """Install the verified search order for all imports during the PEC arm."""
    review = base/"P54_V9_REVIEW_20261021"
    core = base.parent/"JefiPIC-charge_conservation"
    runtime = base.parent/"JefiPIC_Benchmark_A_Gate3_A0v004_refinedPEC_v008"/"v023_runtime"
    host = runtime/"vendor/local_fdtd"
    folders = {key: review/package for key, (package, _) in PARENTS.items()}
    sys.path[:0] = [str(p) for p in (core, runtime, host, *folders.values())]
    imported = {}
    for name, owner in (
            ("jefi_device_mapper_run", folders["DI"]), ("gpu_yee", folders["DG"]),
            ("online_sigma", folders["DI"]), ("gpu_mapper", folders["DI"]),
            ("gpu_surface", folders["DG"]), ("online_half_k", folders["DG"]),
            ("surface_half_k_kernel", folders["DG"]), ("yee_sigma", folders["DS"]),
            ("compact_kernel", folders["DG"]), ("scatter_reduce_kernel", folders["DG"]),
            ("case_contract", folders["BP"]),
            ("jefipic_support.streaming_local", runtime), ("jefipic_support.source_mapper", runtime),
            ("jefipic_local_fdtd.case", host), ("jefipic_local_fdtd.solver3d", host),
            ("vendor.fdtd_core", host)):
        mod = import_module(name)
        target = owner/Path(*name.split(".")).with_suffix(".py")
        if Path(mod.__file__).resolve() != target.resolve():
            raise ValueError(f"Frozen thin-plate PEC module is shadowed: {name}, {mod.__file__}")
        imported[name] = mod
    if Path(sys.modules["vendor"].__file__).resolve() != (host/"vendor"/"__init__.py").resolve():
        raise ValueError("Frozen local-FDTD vendor package is shadowed")
    plate = _load("p55ff_plate_geom", review/ET_DIR/"plate_geom.py")
    return host, plate, imported


def _box_distance(a_lo, a_hi, b_lo, b_hi):
    return np.linalg.norm(np.maximum(np.maximum(a_lo-b_hi, b_lo-a_hi), 0.), axis=-1)


def causal_geometry(cfg, lo, hi, surface, probes):
    """Cover both actual wall positions and the complete mapped shell box."""
    L, C = cfg["length_scale_m"], 299792458.
    dt, dtf = cfg["dt_norm"], cfg["dt_norm"]/FACTOR
    box = np.asarray(cfg["box_m"])/L
    h = np.asarray(surface["spacing"])
    shell_lo = np.asarray(surface["left_boundary"])+.5*h
    shell_hi = shell_lo+(np.asarray(surface["shape"])-1)*h
    incident_to_surface = float(_box_distance(lo, hi, *box))
    shell_to_cic = float(_box_distance(lo, hi, shell_lo, shell_hi))
    shell_to_probes = _box_distance(probes, probes, shell_lo, shell_hi)
    if min(incident_to_surface, shell_to_cic, float(shell_to_probes.min())) <= 2*dt:
        raise ValueError("PEC, CIC or probe separation cannot exclude provisional TF4 surface rows")
    # One fine tick in each travel leg permits the original retarded-index
    # rounding. Source-box support precedes actual particle motion, making
    # this a lower bound on the first observable feedback.
    earliest = (incident_to_surface+shell_to_cic-2*dtf)*L/C
    return dict(incident_to_surface_m=incident_to_surface*L,
                surface_to_push_grid_m=shell_to_cic*L,
                surface_to_probe_m=(shell_to_probes*L).tolist(),
                minimum_surface_history_separation_fine_ticks=min(shell_to_cic, float(shell_to_probes.min()))/dtf,
                causal_earliest_feedback_time_s=earliest)


def _wall_samples(offsets):
    return np.unique(np.concatenate([np.linspace(a, b-1, 9, dtype=np.int64)
                                     for a, b in zip(offsets[:-1], offsets[1:])]))


def odd_wall_query(query, points, tick, guard):
    # Metadata through the required even committed row only widens support.
    # The frozen integrand receives a distinct stricter available-row limit.
    if query.ready != tick+2 or query.solver.last_tick != tick+2 or tick % FACTOR != 2:
        raise ValueError("Odd wall update is not limited to 4*n-2 with 4*n committed")
    field, counts = query.tiled.evaluate(points, tick, tick, guard)
    query.counts += counts
    return field/3.


def wall_direct_check(cp, frozen, direct, query, points, expected, tick, local_step, slots):
    withheld = query.ready-tick
    if withheld == 2:
        first, last, ids = frozen._support(cp, query.history, tick)
        later = [int(cp.count_nonzero(h[tick+1:query.ready+1]).item()) for h in query.history]
    elif withheld == 0:
        first, last = query.first, query.last
        ids = [cp.asnumpy(cp.flatnonzero(a >= 0)) for a in last]
        later = [0]*4
    else:
        raise ValueError("Unexpected row count at the independent wall audit")
    ref = direct(cp, SHAPE, query.left, query.spacing, query.history, first, last, ids,
                 query.dt).evaluate(points[slots], tick, tick, order=4)/3.
    delta = abs(ref-expected[slots])
    ratio = float(np.max(delta/(1e-10+2e-6*np.abs(ref))))
    if not np.isfinite(ratio) or ratio > 1.:
        raise QualityError(f"Wall G4 parity failed at local step {local_step}: {ratio}")
    return dict(local_step=local_step, requested_fine_tick=tick, available_fine_tick=tick,
                committed_fine_tick=query.ready, strict_prefix_direct_samples=len(slots),
                ordered_wall_rows=len(points), max_mixed_ratio=ratio,
                max_absolute_normalized_six_components=np.max(delta, axis=0).tolist(),
                withheld_rows=withheld, withheld_nonzero_by_layout=later,
                nonzero_sampled_wall=bool(np.any(expected[slots] != 0.)))


def run_fine_pec(base, out, cfg, initial, near, lobe_ids, gpu_uuid):
    """Run and record one independent refined-source PEC branch."""
    import cupy as cp

    original_import_paths = sys.path[:]
    try:
        return _run(cp, Path(base).resolve(), Path(out).resolve(), cfg, initial, near, lobe_ids, gpu_uuid)
    except cp.cuda.memory.OutOfMemoryError as exc:
        raise MemoryError(f"CUDA allocation failed during the thin-plate PEC arm: {exc}") from exc
    finally:
        # Constructors and kernel calls can import their original helpers.
        # Restore the host path only once the complete arm has ended.
        sys.path[:] = original_import_paths


def _run(cp, base, out, cfg, initial, near, lobe_ids, gpu_uuid):
    began = perf_counter()
    fe_dir = base/"P54_V9_REVIEW_20261021"/FE_DIR
    source_pins = verify_pec_sources(base, fe_dir)
    fine = _load("p55ff_fine_free_adapter", fe_dir/"fine_free_worker.py")
    frozen, nested, contract, fe_hashes = fine.load_worker_helpers(base)
    crop, dtf, probes_m, probe_clearance, left, h, right = fine._inputs(cfg, initial, near, lobe_ids, nested)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid or cp.cuda.runtime.getDeviceCount() != 1:
        raise ValueError("Only the selected physical GPU UUID may be visible")
    cp.cuda.Device(0).use()
    free, total = map(int, cp.cuda.runtime.memGetInfo())
    if free < STARTUP_BYTES:
        raise MemoryError(f"Need {STARTUP_BYTES/2**30:.3f} GiB after CUDA initialization; found {free/2**30:.3f} GiB")
    min_free = free

    def guard():
        nonlocal min_free
        available = int(cp.cuda.runtime.memGetInfo()[0])
        min_free = min(min_free, available)
        if available < 256 << 20:
            raise MemoryError("Less than 256 MiB GPU free during the online 60-cubed PEC query")

    core, review, pins = frozen.check_sources(base)
    cc, sj, common, cic, tiled, direct, em, transport = frozen._frozen_modules(base, core, review)
    host, plate, modules = _install_pec_modules(base)
    model = modules["jefi_device_mapper_run"]
    case_module = modules["jefipic_local_fdtd.case"]
    if cp.cuda.get_current_stream().ptr != cp.cuda.Stream.null.ptr:
        raise ValueError("The original PEC kernels require the default CUDA stream")
    out.mkdir(parents=True, exist_ok=True)
    L, E0, dt = cfg["length_scale_m"], cfg["field_scale_V_m"], cfg["dt_s"]
    C, dx, coarse_h = frozen.C, h*L, cfg["jefi_source_h_norm"]
    count, species = fine.SPECIES_COUNT, (0, 1)
    selections = (slice(0, fine.LOBE_SPLIT), slice(fine.LOBE_SPLIT, count))
    weight = cfg["macro_weight"]
    charges = weight*cfg["charge_C"]*np.array([-1., 1.])
    masses = weight*np.array([cfg["electron_mass_kg"], cfg["ion_mass_kg"]])
    physical_masses = cp.asarray([cfg["electron_mass_kg"], cfg["ion_mass_kg"]])[:, None, None]
    normalized_charges = charges/(frozen.EPS0*E0*L**2)
    zero = np.zeros_like(initial)
    initial_device = cp.asarray(initial)
    pic = transport({s: initial for s in species}, {s: zero for s in species}, {s: zero for s in species},
                    dt, charges, np.ones(2), masses, *(left*L), *SHAPE,
                    dx, dx, dx, 0., 0., C, [False]*3, [False]*3)
    if any(len(pic.pos[s]) != count or not bool(cp.all(pic.pos[s] == initial_device).item())
           or bool(cp.any(pic.u[s]).item()) for s in species):
        raise ValueError("Frozen PIC initialization changed the paired neutral rest particles")
    lo, hi = cp.asarray(left), cp.asarray(right)
    positions = [pic.pos[s]/L for s in species]
    min_margin = min(float(cp.minimum(cp.min(p-lo), cp.min(hi-p)).item()) for p in positions)
    if not np.isfinite(min_margin) or min_margin <= h:
        raise ValueError("Initial particles do not have complete 60-cubed CIC support")
    solver = sj.StaggeredJefimenkoV61(cp, em, crop, crop, dtf, SLOTS)
    rho, jx, jy, jz = cc.deposit_initial_rho_gpu(cp, positions, normalized_charges, crop, dtf)
    solver.store_tick(0, rho, jx, jy, jz)
    audit = common.ContinuityAudit()
    query_h = nested.QUERY_SCALE*h
    if query_h != coarse_h:
        raise ValueError("The original exact dyadic G4 query spacing changed")
    query = fine.LiveG4(cp, solver, tiled, query_h, nested.QUERY_SCALE*dtf)
    all_nodes = cp.asarray((np.indices(SHAPE).reshape(3, -1).T+.5)*query_h)
    center_probe = nested.make_center_probe(tiled)

    # Preserve the original P55ET geometry and finite-difference parameters.
    # Only source deposition and particle gather use finer spacing.
    plate_probes, probe_plan = plate.check_geometry(cfg, near)
    if not np.array_equal(plate_probes, probes_m):
        raise ValueError("P55FE and P55ET probe coordinates differ")
    local_cfg = {**cfg, "local_h_norm": cfg["local_h_norm"]/2.}
    xyz, normals, area, shapes, offsets, _, surface = model.geometry(local_cfg)
    if tuple(offsets) != plate.FACE_OFFSETS or tuple(surface["shape"]) != tuple(probe_plan["surface_shape"]):
        raise ValueError("Original P55ET surface geometry changed")
    causal = causal_geometry(cfg, left, right, surface, probes_m/L)
    time_grid = np.arange(2*STEPS+1)*(cfg["dt_norm"]/2.)
    payload = np.broadcast_to(0., (len(time_grid), len(xyz), 6))
    case = case_module.SurfaceCase(host, time_grid, payload, None, xyz, normals,
                                   np.repeat(np.arange(6), np.diff(offsets)), area, shapes, offsets,
                                   {"source5_spec": surface})
    geom = case_module.build_local_geometry(case, 2*cfg["local_pml_cells"], 2*cfg["local_guard_cells"])
    geom_report = case_module.validate_geometry(case, geom)
    settings = modules["jefipic_local_fdtd.solver3d"].SolverConfig(cfl=cfg["local_cfl"])
    cpu_yee = modules["jefipic_support.streaming_local"].StreamingLocalFDTD(host, case, geom, settings)
    if cpu_yee.core is not modules["vendor.fdtd_core"]:
        raise ValueError("Local-FDTD initialized with a different vendor core")
    local = modules["gpu_yee"].GpuYee(cp, cpu_yee)
    sigma = modules["online_sigma"].OnlineSigma()
    extractor = model.SurfaceChargeAudit(cp, case, geom, STEPS, L, E0, cfg["box_m"],
                                         extractor_factory=sigma.build_surface)
    native_mapper = modules["jefipic_support.source_mapper"].SurfaceSourceMapper(
        case.area_weight, case.face_shapes, case.face_offsets, surface, case.normal)
    owner = modules["gpu_mapper"].DeviceSurfaceHistory(cp, surface, cfg["dt_norm"], FACTOR,
                                                       STEPS+2, native_mapper, extractor.axial_area_m)
    owner_setup = owner.report()
    if (owner_setup["mapper_plan_sha256"] != MAPPER_PLAN_SHA
            or owner_setup["source_index_sha256"] != SHELL_INDEX_SHA
            or owner_setup["compact_history_bytes"] != SHELL_BYTES
            or owner_setup["compact_source_points"] != SHELL_POINTS):
        raise ValueError("The original P55ET mapper, shell indices or TF4 allocation changed")
    max_boundary, max_local = cp.asarray(0.), cp.asarray(0.)
    normalized_probes = probes_m/L
    probe_specs = [model.grid((1, 1, 1), coarse_h, point-coarse_h/2.) for point in normalized_probes]
    probe_index = cp.zeros(1, dtype=cp.int32)
    scatter_probes = modules["compact_kernel"].launch_compact
    scatter_cic = modules["scatter_reduce_kernel"].launch_compact_reduce
    probe_points = np.ascontiguousarray((normalized_probes-left)*nested.QUERY_SCALE)
    wall_points = np.ascontiguousarray((xyz-left)*nested.QUERY_SCALE)
    p_device, w_device = cp.asarray(probe_points), cp.asarray(wall_points)
    wall_slots = _wall_samples(offsets)
    wall_checks, cic_checks = [], []
    local_updates = 0
    phase = dict.fromkeys(("history_index", "wall_incident", "local_FDTD_and_surface",
                           "passive_fields", "CIC_and_scatter_feedback", "Boris_and_lobes", "V032"), 0.)

    def advance_local(local_step, tick, verify):
        nonlocal local_updates, max_boundary, max_local
        if local_step != local_updates or tick != 2*local_step:
            raise ValueError("Original P55ET local half-step order changed")
        odd = local_step % 2
        started = perf_counter()
        values = odd_wall_query(query, w_device, tick, guard) if odd else query.evaluate(w_device, tick, guard)
        if verify:
            wall_checks.append(wall_direct_check(cp, frozen, direct, query, wall_points, values, tick, local_step, wall_slots))
        incident = cp.asarray(values)
        phase["wall_incident"] += perf_counter()-started
        started = perf_counter()
        local.step()
        residual = extractor.extractor.apply_boundary(local.fields, incident)
        if odd:
            extractor.finalize(local_step, local.fields)
            metrics, _ = owner.publish(extractor.publication)
            extractor.record(metrics)
        elif local_step < 2*STEPS:
            extractor.capture(local_step, local.fields, incident)
        max_boundary = cp.maximum(max_boundary, residual)
        for field in local.fields:
            max_local = cp.maximum(max_local, cp.max(cp.abs(field)))
        local_updates += 1
        phase["local_FDTD_and_surface"] += perf_counter()-started

    read = cp.zeros(len(all_nodes), dtype=cp.int32)
    bad = cp.zeros(1, dtype=cp.int32)
    push = cp.zeros((len(all_nodes), 6), dtype=cp.float64)
    scale = np.asarray([E0]*3+[E0/C]*3)
    device_scale = cp.asarray(scale)
    incident_all = np.empty((STEPS+1, 4, 6))
    scattered_all = np.zeros_like(incident_all)
    counts = np.full((STEPS+1, 2), count, dtype=np.int64)
    momentum = np.empty((STEPS, 2, 3))
    live_nodes = np.empty(STEPS, dtype=np.int64)
    feedback = np.empty(STEPS)
    lobe_momentum = np.empty((STEPS, 2, 2, 3))
    lobe_dipole = np.empty((STEPS+1, 2, 3))
    matched_steps = np.arange(fine.MATCHED_STEPS[0], fine.MATCHED_STEPS[1]+1, dtype=np.int64)
    reconstructed = np.empty((len(matched_steps), 2, 2, 3))
    ring = cp.empty((5, 2, count, 3), dtype=cp.float64)
    verified_centers, max_speed = 0, 0.
    guard()
    cp.cuda.Stream.null.synchronize()
    setup = perf_counter()-began
    loop = perf_counter()
    print("P55FF 60-cubed PEC ready, original local Yee geometry and mapper live", flush=True)
    for n in range(STEPS+1):
        tick = FACTOR*n
        started = perf_counter()
        query.update(tick)
        phase["history_index"] += perf_counter()-started
        if n:
            advance_local(2*n-1, tick-2, n in WALL_ODD_STEPS)
        advance_local(2*n, tick, n in WALL_EVEN_STEPS)
        if owner.fine_tick != tick+1:
            raise ValueError("Original scattered surface TF4 publication clock changed")

        started = perf_counter()
        passive = query.evaluate(p_device, tick, guard)
        incident_all[n] = passive
        for k in range(len(probe_specs) if n < STEPS else 1):
            scattered_all[n, k] = cp.asnumpy(scatter_probes(owner.history, surface, probe_specs[k],
                                                          tick, dtf, owner.source_indices, probe_index))[0]
        phase["passive_fields"] += perf_counter()-started
        started = perf_counter()
        for lobe, selection in enumerate(selections):
            separation = pic.pos[1][selection]-pic.pos[0][selection]
            lobe_dipole[n, lobe] = cp.asnumpy(cp.sum(separation, axis=0))*charges[1]
        if fine.MATCHED_STEPS[0]-2 <= n <= fine.MATCHED_STEPS[1]+2:
            for s in species:
                ring[n % 5, s] = pic.pos[s]
            if n >= fine.MATCHED_STEPS[0]+2:
                reconstructed[n-2-fine.MATCHED_STEPS[0]] = fine.reconstruct_momentum(
                    cp, ring, n-2, dt, physical_masses, weight, C, selections)
        phase["Boris_and_lobes"] += perf_counter()-started
        if n == STEPS:
            break

        started = perf_counter()
        ids = fine.live_cic_indices(cp, cic, pic, read, bad)
        live_nodes[n] = len(ids)
        centers = all_nodes[ids]
        guard()
        center_proof = nested.audit_center_offsets(cp, center_probe, ids, centers, query_h)
        verified_centers += center_proof["checked_centers"]
        field = query.evaluate(centers, tick, guard)
        if n in fine.SPOT_STEPS:
            occupancy = fine.verify_cic_cpu(cp, cic, pic, cp.asnumpy(ids), SHAPE, dx, left*L)
            controls = np.unique(np.linspace(0, len(ids)-1, 25, dtype=np.int64))
            points = np.concatenate((probe_points, cp.asnumpy(centers[cp.asarray(controls)])))
            check = query.check_against_direct(direct, points, np.concatenate((passive, field[controls])), tick)
            check.update(coarse_step=n, CPU_GPU_CIC_read_sets_identical=True, live_CIC_nodes=len(ids),
                         particles_by_species=occupancy)
            cic_checks.append(check)
        reflected = scatter_cic(owner.history, surface, crop, tick, dtf, owner.source_indices, ids.astype(cp.int32))
        feedback[n] = float(cp.max(cp.abs(reflected)).item())
        if not np.isfinite(feedback[n]):
            raise QualityError("Nonfinite scattered field applied to the particle pusher")
        phase["CIC_and_scatter_feedback"] += perf_counter()-started

        started = perf_counter()
        push.fill(0.)
        push[ids] = (cp.asarray(field)+reflected)*device_scale
        push[:, 2] += contract.drive(cfg, n*dt)
        pic.proceed_one_step(*(cp.ascontiguousarray(push[:, j]) for j in range(6)), dx, dx, dx, *SHAPE, 1)
        advanced = [pic.pos[s]/L for s in species]
        for s, coordinates in enumerate(advanced):
            margin = float(cp.minimum(cp.min(coordinates-lo), cp.min(hi-coordinates)).item())
            speed = float(cp.max(cp.linalg.norm(pic.velocity[s], axis=1)).item()/C)
            if len(coordinates) != count or not np.isfinite(margin) or margin <= h or not 0. <= speed < 1.:
                raise QualityError(f"Bad particle coverage, support or relativistic speed at step {n+1}")
            min_margin, max_speed = min(min_margin, margin), max(max_speed, speed)
            momentum[n, s] = cp.asnumpy(cp.sum(pic.u[s], axis=0))*masses[s]
            for lobe, selection in enumerate(selections):
                lobe_momentum[n, lobe, s] = cp.asnumpy(cp.sum(pic.u[s][selection], axis=0))*masses[s]
        phase["Boris_and_lobes"] += perf_counter()-started
        started = perf_counter()
        _, _, _, _, rho = common.split_and_deposit(cc, cp, [solver], positions, advanced,
                                                    normalized_charges, crop, dtf, FACTOR, tick, rho, audit)
        positions = advanced
        phase["V032"] += perf_counter()-started
        if n == 0 or (n+1) % 25 == 0:
            print(f"P55FF PEC {n+1}/{STEPS}, CIC {len(ids)}, {local_updates} local advances, "
                  f"elapsed {perf_counter()-loop:.1f} s", flush=True)

    cp.cuda.Stream.null.synchronize()
    loop_wall = perf_counter()-loop
    ct = audit.report()
    flux = extractor.extractor.flux_audit()
    _, half_k = extractor.half_k.finish()
    tf4 = owner.report()
    sigma_report = sigma.finish(STEPS, flux)
    last_tick = FACTOR*STEPS
    final_tail_zero = not any(bool(cp.any(a[last_tick+1:]).item()) for a in query.history)
    nonzero_steps = np.flatnonzero(feedback > 0.)
    first_feedback = int(nonzero_steps[0]) if len(nonzero_steps) else None
    boundary = float(max_boundary.item())
    local_peak = float(max_local.item())
    if (first_feedback is None or first_feedback*dt < causal["causal_earliest_feedback_time_s"]
            or not np.any(scattered_all[:, 0] != 0.) or not np.any(scattered_all[:-1, 1:] != 0.)
            or not np.isfinite(local_peak) or local_peak == 0.
            or ct["samples"] != last_tick or not ct["exact_CIC_face_continuity_pass"]
            or not ct["rho_history_roundoff_consistency_pass"] or not 0. <= ct["worst_mixed_gate_ratio"] <= 1.
            or query.ready != last_tick or solver.last_tick != last_tick or not final_tail_zero
            or verified_centers != int(live_nodes.sum()) or np.any(live_nodes <= 0)
            or tuple(x["local_step"] for x in wall_checks if x["withheld_rows"]) != tuple(2*n-1 for n in WALL_ODD_STEPS)
            or tuple(x["local_step"] for x in wall_checks if not x["withheld_rows"]) != tuple(2*n for n in WALL_EVEN_STEPS)
            or not any(x["nonzero_sampled_wall"] and any(x["withheld_nonzero_by_layout"][1:]) for x in wall_checks)
            or tuple(x["coarse_step"] for x in cic_checks) != fine.SPOT_STEPS
            or not any(x["nonzero_active_CIC_fields"] for x in cic_checks)):
        raise QualityError("Causal feedback, fully audited 60-cubed source history or same-history G4 check failed")
    if (local_updates != 2*STEPS+1 or extractor.count != STEPS or extractor.captured is not None
            or flux["frames_checked"] != STEPS or not flux["pass_flux_gates"]
            or half_k["even_half_steps"] != STEPS or half_k["odd_half_steps"] != STEPS
            or half_k["fallback_half_steps"] != 0
            or tf4["published_finalized_frames"] != STEPS or tf4["last_finalized_fine_tick"] != last_tick-4
            or not tf4["all_published_rows_verified_zero_interior"] or boundary != 0.
            or not np.all((extractor.transfer_gate >= 0.) & (extractor.transfer_gate <= 1.))
            or not np.all((extractor.mapper_defects >= 0.) & (extractor.mapper_defects <= 64*np.finfo(np.float64).eps))):
        raise QualityError("Original local Yee, sigma/K, mapper or TF4 gate failed")

    timing = np.arange(STEPS+1)*dt
    inc, scat = incident_all*scale, scattered_all*scale
    arrays = dict(steps=np.arange(STEPS+1), field_t_s=timing, point_m=probes_m[:1],
                  fields_SI=inc[:, :1]+scat[:, :1], incident_SI=inc[:, :1], scattered_SI=scat[:, :1],
                  near_t_s=timing[:-1], near_point_m=probes_m[1:], near_fields_SI=inc[:-1, 1:]+scat[:-1, 1:],
                  near_incident_SI=inc[:-1, 1:], near_scattered_SI=scat[:-1, 1:],
                  momentum_t_s=(np.arange(STEPS)+.5)*dt, momentum_kg_m_s=momentum,
                  counts=counts, live_CIC_nodes=live_nodes, max_scatter_push_norm=feedback,
                  lobe_momentum_kg_m_s=lobe_momentum, lobe_dipole_C_m=lobe_dipole,
                  lobe_matched_coarse_steps=matched_steps,
                  lobe_reconstructed_momentum_kg_m_s=reconstructed,
                  lobe_particle_counts_per_species=np.asarray([fine.LOBE_SPLIT, count-fine.LOBE_SPLIT]),
                  surface_net_charge_C=extractor.charge_C,
                  surface_net_charge_columns=np.asarray(model.SURFACE_CHARGE_COLUMNS),
                  surface_centered_pz_C_m=extractor.pz_C_m,
                  surface_integral_Kz_A_m=extractor.integral_Kz_A_m,
                  surface_transfer_gate_ratio=extractor.transfer_gate, mapper_defects=extractor.mapper_defects)
    if any(not np.isfinite(a).all() for a in arrays.values() if a.dtype.kind == "f"):
        raise QualityError("Nonfinite compact PEC output")
    guard()
    pending = out/"FINE_PEC_OBSERVABLES.tmp.npz"
    np.savez_compressed(pending, **arrays)
    pending.replace(out/OBS)
    receipt = dict(status="P55FF_FINE_PEC_COMPLETE", case_id=cfg["case_id"], branch="PEC",
                   observations_sha256=sha256((out/OBS).read_bytes()).hexdigest(), GPU_UUID=gpu_uuid,
                   GPU_total_bytes=total, GPU_start_free_bytes=free, GPU_min_free_bytes_sampled=min_free,
                   history_payload_bytes=VOLUME_BYTES+SHELL_BYTES, source_history_slots=SLOTS,
                   source_shape=list(SHAPE), gather_shape=list(SHAPE),
                   source_spacing_m=dx, gather_spacing_m=dx,
                   source_lower_m=(left*L).tolist(), source_upper_m=(right*L).tolist(),
                   particles_per_species=count, particle_pushes=STEPS,
                   local_updates=local_updates, local_FDTD_steps=local_updates, surface_frames=extractor.count,
                   continuity=ct, history_last_committed_tick=last_tick, future_history_exact_zero=final_tail_zero,
                   deposition_time_factor=FACTOR, max_particle_speed_over_c=max_speed,
                   min_source_margin_norm=min_margin, passive_probe_clearance_m=probe_clearance.tolist(),
                   passive_probe_plan=probe_plan, passive_probe_clock_buffer_coarse_steps=0,
                   local_geometry=geom_report, max_boundary_residual=boundary, max_abs_local_field_norm=local_peak,
                   sigma=sigma_report, flux=flux, half_K=half_k, TF4=tf4,
                   nonzero_feedback_boris_steps=len(nonzero_steps),
                   first_nonzero_feedback_step_zero_based=first_feedback,
                   first_nonzero_feedback_push_time_s=first_feedback*dt,
                   causal_earliest_feedback_time_s=causal["causal_earliest_feedback_time_s"],
                   incident_to_PEC_and_scattered_causality=causal,
                   verified_CIC_gather_center_requests=verified_centers,
                   exact_rho_self_zero_and_six_adjacent_face_offsets_every_live_query=True,
                   wall_G4_six_component_spot_checks=wall_checks,
                   same_history_G4_spot_checks=cic_checks,
                   wall_query_counts={"odd": STEPS, "even": STEPS+1, "points_each": len(xyz)},
                   wall_odd_available_fine_tick_rule="4*n-2, with 4*n source tick committed",
                   tiled_total_and_selected_pairs=query.counts.tolist(),
                   maximum_active_exact_nonzero_source_tiles=query.maximum_active_tiles.tolist(),
                   frozen_sources={**source_pins, **fe_hashes, **pins}, initialization_sha256=cfg["particle_sha256"],
                   new_large_step_files=0, setup_wall_s=setup, loop_wall_s=loop_wall,
                   loop_host_phase_wall_s=phase, worker_wall_s=perf_counter()-began)
    text = json.dumps(receipt, indent=2, allow_nan=False, default=_json_value)+"\n"
    temp_audit = out/"FINE_PEC_AUDIT.json.tmp"
    temp_audit.write_text(text, encoding="utf-8")
    temp_audit.replace(out/AUDIT)
    return receipt
