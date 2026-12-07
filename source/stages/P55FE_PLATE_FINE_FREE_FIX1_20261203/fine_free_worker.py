"""Advance only the original P55ET FREE arm on the nested 60^3 source/gather grid."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


OBS = "FINE_FREE_OBSERVABLES.npz"
AUDIT = "FINE_FREE_AUDIT.json"
STEPS = 778
FACTOR = 4
SLOTS = FACTOR*(STEPS+2)+8
SOURCE_SHAPE = (60, 60, 60)
SPECIES_COUNT = 42168
LOBE_SPLIT = 28112
SPOT_STEPS = (0, 16, 32, 64, 256, 599)
MATCHED_STEPS = (153, 452)
DOMAINS = {
    "fb_free_source": ("P55FB_THIN_PLATE_SAME_TRACK_20261203", "jefi_replay.py",
                       "b3c00f6fd290b67a2dcd190391226aaa2d0420c67086775e8373c85d75d54a86"),
    "fd_exact_centers": ("P55FD_NESTED_SOURCE_REFINEMENT_20261203", "nested_replay.py",
                        "c62a63f26f31d2a695e7083bfb2f73175d1c10be0aafb8db77c73f775cb44257"),
}
DRIVE_SHA256 = "ac25d62f42e87351f2788ebc8b6863a80a2a3909e1b2bb14b38517627c618024"
HISTORY_BYTES = (4*60**3+3*61*60**2)*SLOTS*8
STARTUP_BYTES = HISTORY_BYTES + (512 << 20)


def verified_helper_paths(base):
    """Hash the three original adapters without importing any CUDA modules."""
    review = Path(base).resolve()/"P54_V9_REVIEW_20261021"
    helpers = [(name, review/package/file, expected) for name, (package, file, expected) in DOMAINS.items()]
    # Only drive() is needed from this byte-identical copy of the P55BO source.
    drive_path = Path(__file__).resolve().parent/"frozen"/"case_contract.py"
    helpers.append(("bo_free_drive", drive_path, DRIVE_SHA256))
    verified = []
    for name, path, expected in helpers:
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Frozen FREE adapter differs from its recorded SHA256: {path}")
        verified.append((name, path, digest))
    return verified


def load_worker_helpers(base):
    """Load the three original adapters by path and exact source hash."""
    loaded, hashes = [], {}
    for name, path, digest in verified_helper_paths(base):
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        hashes[str(path)] = digest
        loaded.append(module)
    return (*loaded, hashes)


class LiveG4:
    """Use frozen native spatial tiles, with their bounds limited to committed rows."""

    def __init__(self, cp, solver, tiled, spacing, dt):
        self.cp, self.solver, self.dt = cp, solver, dt
        self.history = (solver.base.rho_GPU, solver.Jx_face_GPU, solver.Jy_face_GPU, solver.Jz_face_GPU)
        self.sentinel = FACTOR*STEPS+1
        self.ready = -1
        self.first = tuple(cp.full(a.shape[1], self.sentinel, dtype=cp.int16) for a in self.history)
        self.last = tuple(cp.full(a.shape[1], -1, dtype=cp.int16) for a in self.history)
        ids = tuple(np.arange(a.shape[1], dtype=np.int64) for a in self.history)
        self.left, self.spacing = np.zeros(3), np.full(3, spacing)
        self.tiled = tiled(cp, SOURCE_SHAPE, self.left, self.spacing, self.history,
                           self.first, self.last, ids, dt)
        self.registered = tuple((tiles, cp.maximum(tiles, 0), tiles >= 0, bounds, geometry)
                                for tiles, bounds, geometry in self.tiled.tables)
        self.counts = np.zeros((4, 2), dtype=np.int64)
        self.maximum_active_tiles = np.zeros(4, dtype=np.int64)

    def update(self, tick):
        cp = self.cp
        if tick != self.solver.last_tick or tick != self.ready + (1 if self.ready < 0 else FACTOR):
            raise ValueError("Unexpected TF4 clock in the live natural half-step query")
        active_tables = []
        for i, (history, first, last) in enumerate(zip(self.history, self.first, self.last)):
            for row in range(self.ready+1, tick+1):
                active = history[row] != 0.
                cp.copyto(first, np.int16(row), where=active & (last < 0))
                cp.copyto(last, np.int16(row), where=active)
            tiles, indices, valid, bounds, geom = self.registered[i]
            minimum = cp.where(valid, first[indices], self.sentinel).min(axis=1)
            maximum = cp.where(valid, last[indices], -1).max(axis=1)
            # Inactive tiles contain only exact zeros up to the committed tick.
            # Each retained tile uses the original +/-3 time-slot guard.
            active_tiles = cp.flatnonzero(maximum >= 0)
            active_bounds = bounds[active_tiles]
            active_bounds[:, 6] = cp.maximum(minimum[active_tiles]-3, 0)*self.dt
            active_bounds[:, 7] = (maximum[active_tiles]+3)*self.dt
            active_tables.append((tiles[active_tiles], active_bounds, geom))
            self.maximum_active_tiles[i] = max(self.maximum_active_tiles[i], len(active_tiles))
        self.tiled.tables = active_tables
        self.ready = tick

    def evaluate(self, points, tick, guard):
        if tick != self.ready or tick != self.solver.last_tick:
            raise ValueError("G4 query requested an unavailable source prefix")
        field, counts = self.tiled.evaluate(points, tick, tick, guard)
        self.counts += counts
        return field/3.

    def check_against_direct(self, direct, points, expected, tick):
        cp = self.cp
        if tick != self.ready or tick != self.solver.last_tick:
            raise ValueError("Direct G4 spot check requested an unavailable source prefix")
        ids = [cp.asnumpy(cp.flatnonzero(last >= 0)) for last in self.last]
        field = direct(cp, SOURCE_SHAPE, self.left, self.spacing, self.history,
                       self.first, self.last, ids, self.dt).evaluate(points, tick, tick, order=4)/3.
        delta = np.abs(expected-field)
        ratio = float(np.max(delta/(1e-10+2e-6*np.abs(field))))
        if not np.isfinite(ratio) or ratio > 1.:
            raise ValueError(f"Live and independent direct G4 fields differ at tick {tick}: {ratio}")
        return dict(fine_tick=tick, committed_fine_tick=self.solver.last_tick,
                    available_fine_tick=tick, passive_probe_count=4,
                    tested_CIC_centers=len(points)-4, max_mixed_ratio=ratio,
                    max_absolute_normalized_six_components=np.max(delta, axis=0).tolist(),
                    nonzero_active_CIC_fields=bool(np.any(expected[4:] != 0.)))


def live_cic_indices(cp, cic, pic, read, bad):
    """Same GPU enumeration as P55ET, on the current 60^3 particle gather grid."""
    read.fill(0)
    bad.fill(0)
    for species in range(2):
        count = len(pic.pos[species])
        if count != SPECIES_COUNT:
            raise ValueError(f"Particle count changed before CIC read enumeration for species {species}")
        blocks = (count+pic.threadsperblock-1)//pic.threadsperblock
        cic._mark_find_em_cic_reads[blocks, pic.threadsperblock](
            pic.pos[species], count, pic.nx, pic.ny, pic.nz, pic.dx, pic.dy, pic.dz,
            pic.left_bound_x, pic.left_bound_y, pic.left_bound_z,
            pic.right_bound_x, pic.right_bound_y, pic.right_bound_z, read, bad)
    ids = cp.flatnonzero(read)
    if int(bad[0].item()) or not len(ids):
        raise ValueError("Invalid live CIC read set before the frozen Boris push")
    return ids


def verify_cic_cpu(cp, cic, pic, indices, shape, dx, left):
    pos = {s: cp.asnumpy(pic.pos[s]) for s in range(2)}
    mask, detail = cic.union_cpu_species(pos, shape, [dx]*3, left, SPECIES_COUNT)
    if not np.array_equal(np.flatnonzero(mask), indices):
        raise ValueError("GPU and independent CPU live fine-grid CIC read sets differ")
    return detail


def reconstruct_momentum(cp, position_ring, n, dt, physical_masses, weight, c, selections):
    """Match the archived P55EZ five-position reconstruction and SI sums."""
    central = position_ring[n % 5]
    before = position_ring[(n-1) % 5]-central
    after = position_ring[(n+1) % 5]-central
    far_before = position_ring[(n-2) % 5]-central
    far_after = position_ring[(n+2) % 5]-central
    velocity = (8.*(after-before)-(far_after-far_before))/(12.*dt)
    beta2 = cp.sum(velocity*velocity, axis=-1, keepdims=True)/c**2
    if not bool(cp.all(cp.isfinite(beta2) & (beta2 < 1.)).item()):
        raise ValueError(f"Nonfinite or superluminal matched position-derived momentum at {n}")
    gamma = 1./cp.sqrt(1.-beta2)
    momentum = physical_masses*gamma*velocity
    return weight*np.stack([cp.asnumpy(cp.sum(momentum[:, selection], axis=1))
                            for selection in selections])


def _inputs(cfg, initial, near, lobe_ids, nested):
    if (cfg["case_id"] != "P55DK_PEC_PLATE_BIMODAL_TOPHAT_V1:D072"
            or cfg["steps"] != STEPS or cfg["timefactor"] != FACTOR
            or cfg["particles_per_species"] != SPECIES_COUNT or cfg["drive_axis"] != "z"
            or initial.shape != (SPECIES_COUNT, 3) or initial.dtype != np.float64
            or not np.isfinite(initial).all() or lobe_ids.shape != (SPECIES_COUNT,)
            or np.any(lobe_ids[:LOBE_SPLIT] != 0) or np.any(lobe_ids[LOBE_SPLIT:] != 1)):
        raise ValueError("Unexpected archived thin-plate FREE configuration, clock or populations")
    _, crop, dtf = nested.geometry(cfg)
    probes_m = np.concatenate((np.asarray(cfg["probes_m"], dtype=float), near))
    left = np.asarray(crop["left_boundary"])
    h = crop["spacing"][0]
    right = left + h*np.asarray(SOURCE_SHAPE)
    L = cfg["length_scale_m"]
    # Every passive receiver is separated from the entire V032 source box.
    points = probes_m/L
    distances = np.linalg.norm(np.maximum(np.maximum(left-points, points-right), 0.), axis=1)
    if probes_m.shape != (4, 3) or not np.isfinite(probes_m).all() or not np.all(distances > 2*dtf):
        raise ValueError("Original passive probes must be disjoint from the fine source box")
    return crop, dtf, probes_m, distances*L, left, h, right


def run_fine_free(base, out, cfg, initial, near, lobe_ids, gpu_uuid):
    """Run the independent 778-step FREE branch and publish compact observations."""
    import cupy as cp

    try:
        return _run_fine_free(cp, base, out, cfg, initial, near, lobe_ids, gpu_uuid)
    except cp.cuda.memory.OutOfMemoryError as exc:
        raise MemoryError(f"CUDA allocation failed in the online 60-cubed FREE worker: {exc}") from exc


def _run_fine_free(cp, base, out, cfg, initial, near, lobe_ids, gpu_uuid):
    started = perf_counter()
    base, out = Path(base).resolve(), Path(out).resolve()
    frozen, nested, contract, helper_hashes = load_worker_helpers(base)
    crop, dtf, probes_m, distances, left, h, right = _inputs(cfg, initial, near, lobe_ids, nested)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid or cp.cuda.runtime.getDeviceCount() != 1:
        raise ValueError("The worker requires exactly the selected physical GPU UUID")
    cp.cuda.Device(0).use()
    start_free, gpu_total = map(int, cp.cuda.runtime.memGetInfo())
    if start_free < STARTUP_BYTES:
        raise MemoryError(f"Need {STARTUP_BYTES/2**30:.3f} GiB after CUDA initialization; "
                          f"found {start_free/2**30:.3f} GiB")
    min_free = start_free

    def guard():
        nonlocal min_free
        free = int(cp.cuda.runtime.memGetInfo()[0])
        min_free = min(min_free, free)
        if free < 256 << 20:
            raise MemoryError("Less than 256 MiB GPU free during the online 60-cubed FREE query")

    core, review, pins = frozen.check_sources(base)
    cc, sj, common, cic, tiled, direct, em, transport = frozen._frozen_modules(base, core, review)
    out.mkdir(parents=True, exist_ok=True)
    L, E0, dt = cfg["length_scale_m"], cfg["field_scale_V_m"], cfg["dt_s"]
    C = frozen.C
    count = SPECIES_COUNT
    species = (0, 1)
    selections = (slice(0, LOBE_SPLIT), slice(LOBE_SPLIT, count))
    zero = np.zeros_like(initial)
    charges = cfg["macro_weight"]*cfg["charge_C"]*np.array([-1., 1.])
    masses = cfg["macro_weight"]*np.array([cfg["electron_mass_kg"], cfg["ion_mass_kg"]])
    physical_masses = cp.asarray([cfg["electron_mass_kg"], cfg["ion_mass_kg"]])[:, None, None]
    charge_norm = charges/(frozen.EPS0*E0*L**2)
    dx = h*L
    initial_gpu = cp.asarray(initial)
    pic = transport({0: initial, 1: initial}, {0: zero, 1: zero}, {0: zero, 1: zero},
                    dt, charges, np.ones(2), masses, *(left*L), *SOURCE_SHAPE,
                    dx, dx, dx, 0., 0., C, [False]*3, [False]*3)
    if any(len(pic.pos[s]) != count or not bool(cp.all(pic.pos[s] == initial_gpu).item())
           or bool(cp.any(pic.u[s]).item()) for s in species):
        raise ValueError("Frozen PIC initialization did not preserve the paired neutral rest positions")
    lo, hi = cp.asarray(left), cp.asarray(right)
    positions = [pic.pos[s]/L for s in species]
    min_margin = min(float(cp.minimum(cp.min(p-lo), cp.min(hi-p)).item()) for p in positions)
    if not np.isfinite(min_margin) or min_margin <= h:
        raise ValueError("Paired rest coordinates are outside the fully supported fine CIC source box")
    solver = sj.StaggeredJefimenkoV61(cp, em, crop, crop, dtf, SLOTS)
    rho, jx, jy, jz = cc.deposit_initial_rho_gpu(cp, positions, charge_norm, crop, dtf)
    solver.store_tick(0, rho, jx, jy, jz)
    audit = common.ContinuityAudit()
    # Reuse P55FD's equivalent query units and frozen device self-offset check.
    # Translate off-lattice passive coordinates in the same units and restore
    # the original field normalization in LiveG4.evaluate.
    query_h = nested.QUERY_SCALE*h
    if query_h != cfg["jefi_source_h_norm"]:
        raise ValueError("Scaled G4 query spacing is not the frozen exact dyadic spacing")
    query = LiveG4(cp, solver, tiled, query_h, nested.QUERY_SCALE*dtf)
    all_nodes = cp.asarray((np.indices(SOURCE_SHAPE).reshape(3, -1).T + .5)*query_h)
    probe_points = np.ascontiguousarray((probes_m/L-left)*nested.QUERY_SCALE)
    passive_points = cp.asarray(probe_points)
    center_probe = nested.make_center_probe(tiled)
    read = cp.zeros(len(all_nodes), dtype=cp.int32)
    bad = cp.zeros(1, dtype=cp.int32)
    push = cp.zeros((len(all_nodes), 6), dtype=cp.float64)
    scale = np.asarray([E0]*3+[E0/C]*3)
    device_scale = cp.asarray(scale)
    passive_fields = np.empty((STEPS+1, 4, 6))
    momentum = np.empty((STEPS, 2, 3))
    lobe_momentum = np.empty((STEPS, 2, 2, 3))
    lobe_dipole = np.empty((STEPS+1, 2, 3))
    matched_steps = np.arange(MATCHED_STEPS[0], MATCHED_STEPS[1]+1, dtype=np.int64)
    reconstructed = np.empty((len(matched_steps), 2, 2, 3))
    positions_ring = cp.empty((5, 2, count, 3), dtype=cp.float64)
    live_nodes = np.empty(STEPS, dtype=np.int64)
    spot_checks = []
    verified_centers, max_speed = 0, 0.
    guard()
    setup = perf_counter()-started
    loop = perf_counter()

    for n in range(STEPS+1):
        tick = FACTOR*n
        query.update(tick)
        passive = query.evaluate(passive_points, tick, guard)
        passive_fields[n] = passive*scale
        # Both lobes are paired and neutral, so their dipoles are origin independent.
        for lobe, selection in enumerate(selections):
            separation = pic.pos[1][selection]-pic.pos[0][selection]
            lobe_dipole[n, lobe] = cp.asnumpy(cp.sum(separation, axis=0))*charges[1]
        if MATCHED_STEPS[0]-2 <= n <= MATCHED_STEPS[1]+2:
            for s in species:
                positions_ring[n % 5, s] = pic.pos[s]
            if n >= MATCHED_STEPS[0]+2:
                reconstructed[n-2-MATCHED_STEPS[0]] = reconstruct_momentum(
                    cp, positions_ring, n-2, dt, physical_masses, cfg["macro_weight"], C, selections)
        if n == STEPS:
            break

        ids = live_cic_indices(cp, cic, pic, read, bad)
        live_nodes[n] = len(ids)
        centers = all_nodes[ids]
        guard()
        center_evidence = nested.audit_center_offsets(cp, center_probe, ids, centers, query_h)
        verified_centers += center_evidence["checked_centers"]
        field = query.evaluate(centers, tick, guard)
        if n in SPOT_STEPS:
            ids_host = cp.asnumpy(ids)
            occupancy = verify_cic_cpu(cp, cic, pic, ids_host, SOURCE_SHAPE, dx, left*L)
            controls = np.unique(np.linspace(0, len(ids)-1, 25, dtype=np.int64))
            independent_points = np.concatenate((probe_points, cp.asnumpy(centers[cp.asarray(controls)])))
            check = query.check_against_direct(direct, independent_points,
                                               np.concatenate((passive, field[controls])), tick)
            check.update(coarse_step=n, CPU_GPU_CIC_read_sets_identical=True,
                         live_CIC_nodes=len(ids), particles_by_species=occupancy)
            spot_checks.append(check)
        push.fill(0.)
        push[ids] = cp.asarray(field)*device_scale
        push[:, 2] += contract.drive(cfg, n*dt)
        pic.proceed_one_step(*(cp.ascontiguousarray(push[:, i]) for i in range(6)),
                             dx, dx, dx, *SOURCE_SHAPE, 1)
        advanced = [pic.pos[s]/L for s in species]
        for s, coordinates in enumerate(advanced):
            margin = float(cp.minimum(cp.min(coordinates-lo), cp.min(hi-coordinates)).item())
            speed = float(cp.max(cp.linalg.norm(pic.velocity[s], axis=1)).item()/C)
            if len(coordinates) != count or not np.isfinite(margin) or margin <= h or not 0. <= speed < 1.:
                raise ValueError(f"Particle count, source guard or relativistic bound failed at step {n+1}")
            min_margin, max_speed = min(min_margin, margin), max(max_speed, speed)
            momentum[n, s] = cp.asnumpy(cp.sum(pic.u[s], axis=0))*masses[s]
            for lobe, selection in enumerate(selections):
                lobe_momentum[n, lobe, s] = cp.asnumpy(cp.sum(pic.u[s][selection], axis=0))*masses[s]
        _, _, _, _, rho = common.split_and_deposit(cc, cp, [solver], positions, advanced,
                                                    charge_norm, crop, dtf, FACTOR, tick, rho, audit)
        positions = advanced
        if n == 0 or (n+1) % 25 == 0:
            print(f"P55FE FREE {n+1}/{STEPS} CIC {len(ids)}/{len(all_nodes)}, "
                  f"elapsed {perf_counter()-loop:.1f} s", flush=True)

    cp.cuda.Stream.null.synchronize()
    loop_wall = perf_counter()-loop
    continuity = audit.report()
    final_tick = FACTOR*STEPS
    future_zero = not any(bool(cp.any(a[final_tick+1:]).item()) for a in query.history)
    if (tuple(check["coarse_step"] for check in spot_checks) != SPOT_STEPS
            or not any(check["nonzero_active_CIC_fields"] for check in spot_checks)
            or solver.last_tick != final_tick or query.ready != final_tick or not future_zero
            or continuity["samples"] != final_tick or not continuity["exact_CIC_face_continuity_pass"]
            or not continuity["rho_history_roundoff_consistency_pass"]
            or not 0. <= continuity["worst_mixed_gate_ratio"] <= 1.
            or verified_centers != int(live_nodes.sum()) or np.any(live_nodes <= 0)):
        raise ValueError(f"Incomplete online FREE history or frozen V032 gate failed: {continuity}")
    guard()
    times = np.arange(STEPS+1)*dt
    far, near_fields = passive_fields[:, :1], passive_fields[:-1, 1:]
    arrays = dict(steps=np.arange(STEPS+1), field_t_s=times, point_m=probes_m[:1],
                  fields_SI=far, incident_SI=far, scattered_SI=np.zeros_like(far),
                  near_t_s=times[:-1], near_point_m=probes_m[1:], near_fields_SI=near_fields,
                  near_incident_SI=near_fields, near_scattered_SI=np.zeros_like(near_fields),
                  momentum_t_s=(np.arange(STEPS)+.5)*dt, momentum_kg_m_s=momentum,
                  counts=np.full((STEPS+1, 2), count, dtype=np.int64), live_CIC_nodes=live_nodes,
                  max_scatter_push_norm=np.zeros(STEPS),
                  lobe_momentum_kg_m_s=lobe_momentum, lobe_dipole_C_m=lobe_dipole,
                  lobe_matched_coarse_steps=matched_steps,
                  lobe_reconstructed_momentum_kg_m_s=reconstructed,
                  lobe_particle_counts_per_species=np.asarray([LOBE_SPLIT, count-LOBE_SPLIT], dtype=np.int64))
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Nonfinite compact 60-cubed FREE outputs")
    pending = out/"FINE_FREE_OBSERVABLES.tmp.npz"
    np.savez_compressed(pending, **arrays)
    pending.replace(out/OBS)
    receipt = dict(status="P55FE_FINE_FREE_COMPLETE", case_id=cfg["case_id"], branch="FREE",
                   observations_sha256=sha256((out/OBS).read_bytes()).hexdigest(), GPU_UUID=gpu_uuid,
                   GPU_total_bytes=gpu_total, GPU_start_free_bytes=start_free,
                   GPU_min_free_bytes_sampled=min_free, history_payload_bytes=HISTORY_BYTES,
                   history_slots=SLOTS, source_shape=list(SOURCE_SHAPE), gather_shape=list(SOURCE_SHAPE),
                   source_spacing_m=dx, gather_spacing_m=dx,
                   source_lower_m=(left*L).tolist(), source_upper_m=(right*L).tolist(),
                   particle_pushes=STEPS, particles_per_species=count, local_FDTD_steps=0,
                   nonzero_feedback_boris_steps=0, surface_frames=0, new_large_step_files=0,
                   continuity=continuity, history_last_committed_tick=final_tick,
                   deposition_time_factor=FACTOR, future_history_exact_zero=future_zero,
                   passive_probe_clearance_m=distances.tolist(), passive_probe_clock_buffer_coarse_steps=0,
                   min_source_margin_norm=min_margin, max_particle_speed_over_c=max_speed,
                   verified_CIC_gather_center_requests=verified_centers,
                   exact_rho_self_zero_and_six_adjacent_face_offsets_every_live_query=True,
                   lobe_reconstructed_momentum_coarse_step_bounds=list(MATCHED_STEPS),
                   lobe_reconstructed_momentum_clock="P55EZ five-point central position stencil at integer coarse ticks",
                   same_history_G4_spot_checks=spot_checks,
                   tiled_total_and_selected_pairs=query.counts.tolist(),
                   maximum_active_exact_nonzero_source_tiles=query.maximum_active_tiles.tolist(),
                   query_geometry_units_multiplier=nested.QUERY_SCALE,
                   field_units_after_query_multiplier=1./nested.QUERY_SCALE,
                   initialization_sha256=cfg["particle_sha256"], frozen_sources={**pins, **helper_hashes},
                   setup_wall_s=setup, loop_wall_s=loop_wall, worker_wall_s=perf_counter()-started)
    frozen._write_json(out/AUDIT, receipt)
    return receipt
