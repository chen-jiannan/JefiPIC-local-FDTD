"""Read the sealed thin-plate input and existing PEC/FREE reference evidence."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


FE_DIR = "P55FE_PLATE_FINE_FREE_FIX1_20261203"
FE_MANIFEST_SHA256 = "6faecdf9ffc1df6e78b4eec09615d3935f6f46a08d49d85c18904d1180d69d3a"
FE_RESULT = "P55FE_PLATE_FINE_FREE_RESULTS.zip"
FE_RESULT_SHA256 = "07553d0fd62e090d368f77ec34ca3be42207c07d0b662ef91013d6f4b4b0c204"
V036_DIR = "V036_farfield_distance_observation_scaling_V2"
REVIEW_DIR = "P54_V9_REVIEW_20261021"
FE_RUN_ROOT = Path("V036_P54_25K_ONLINE_PILOT/p55et_plate_g4/fine_free_60")
FE_OBS = "FINE_FREE_OBSERVABLES.npz"
FE_AUDIT = "FINE_FREE_AUDIT.json"
FE_ALIGNED = "FREE_MATCHED.npz"
STEPS = 778
NATIVE_SLOTS = 3128
PARTICLES = 42168
NATIVE_STEPS = 2 * STEPS
FINE_SOURCE_M = .00125 / 3.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def load_fe_adapter(fe_dir):
    manifest = fe_dir / "MANIFEST.json"
    require(digest(manifest) == FE_MANIFEST_SHA256, "Installed P55FE Fix1 manifest differs")
    for name, entry in json.loads(manifest.read_bytes())["files"].items():
        path = (fe_dir / name).resolve()
        require(fe_dir.resolve() in path.parents and path.stat().st_size == entry["bytes"]
                and digest(path) == entry["sha256"], f"Installed P55FE Fix1 input differs: {name}")
    spec = spec_from_file_location("p55ff_verified_fe_inputs", fe_dir / "reuse_online.py")
    adapter = module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def read_fe_archive(here):
    path = here / "evidence" / FE_RESULT
    require(digest(path) == FE_RESULT_SHA256, "The uploaded P55FE Fix1 result archive SHA256 differs")
    with ZipFile(path) as archive:
        catalog = json.loads(archive.read("RESULT_CATALOG.json"))
        members = archive.namelist()
        require(len(members) == len(set(members)) and set(members) == set(catalog) | {"RESULT_CATALOG.json"},
                "P55FE result archive catalog did not cover exactly all members")
        payload = {name: archive.read(name) for name in catalog}
    require(all(sha256(value).hexdigest() == catalog[name] for name, value in payload.items()),
            "P55FE result archive member SHA256 differs")
    return payload, catalog


def check_arrays(bank, shapes, label):
    for name, shape in shapes.items():
        value = bank[name]
        require(value.shape == shape and np.isfinite(value).all(), f"{label} has invalid {name}")


def far_at_times(obs, times):
    require(obs["field_t_s"][0] <= times[0] <= times[-1] <= obs["field_t_s"][-1],
            "Reference far comparison would extrapolate")
    return np.stack([np.interp(times, obs["field_t_s"], c) for c in obs["fields_SI"][:, 0].T], axis=1)[:, None, :]


def check_fe_run(fe, data):
    scope, plan, audit, report = (json.loads(fe[name]) for name in
                                  ("RUN_SCOPE.json", "PLAN.json", FE_AUDIT, "FREE_COMPARISON.json"))
    case_id = data["cfg"]["case_id"]
    require(scope["run_requested"] is True and scope["status"] == "P55FE_ONLINE_FREE_COMPARED"
            and scope["execution_exit_code"] == 0 and scope["online_60_FREE"] == "MEASURED"
            and scope["completed_60_FREE_Boris_steps"] == scope["new_60_FREE_Boris_steps"] == STEPS
            and all(scope[k] == 0 for k in ("new_PEC_steps", "new_WarpX_steps", "new_20cube_steps",
                                            "new_40cube_steps", "new_large_per_step_files"))
            and scope["case_id"] == plan["case_id"] == audit["case_id"] == report["case_id"] == case_id
            and plan["P55FE_manifest_sha256"] == FE_MANIFEST_SHA256 and plan["parents"] == data["identity"]
            and plan["source_shape"] == audit["gather_shape"] == audit["source_shape"] == [60] * 3
            and abs(plan["source_spacing_m"] - audit["source_spacing_m"]) <= 1e-18
            and abs(audit["source_spacing_m"] - FINE_SOURCE_M) <= 1e-18
            and abs(audit["gather_spacing_m"] - FINE_SOURCE_M) <= 1e-18
            and plan["source_history_slots"] == audit["history_slots"] == NATIVE_SLOTS
            and audit["initialization_sha256"] == data["cfg"]["particle_sha256"]
            and audit["status"] == "P55FE_FINE_FREE_COMPLETE" and audit["branch"] == "FREE"
            and audit["particles_per_species"] == PARTICLES and audit["particle_pushes"] == STEPS
            and audit["local_FDTD_steps"] == audit["nonzero_feedback_boris_steps"] == audit["surface_frames"] == 0,
            "Original P55FE result does not seal a complete matching 60³ FREE run")
    continuity = audit["continuity"]
    require(audit["history_last_committed_tick"] == continuity["samples"] == 4 * STEPS
            and audit["deposition_time_factor"] == 4 and audit["future_history_exact_zero"] is True
            and audit["exact_rho_self_zero_and_six_adjacent_face_offsets_every_live_query"] is True
            and continuity["exact_CIC_face_continuity_pass"] is True
            and continuity["rho_history_roundoff_consistency_pass"] is True
            and 0 <= continuity["worst_mixed_gate_ratio"] <= 1
            and report["recorded_steps"] == STEPS and report["far_samples"] == 164,
            "Original P55FE V032, history, or gather audit disagrees")
    return plan, audit, report


def read_compact_free(adapter, fe, data):
    saved = adapter.arrays(fe[FE_ALIGNED])
    case, times, near = (data[name] for name in ("cfg", "times", "near"))
    dt = case["dt_s"]
    check_arrays(saved, dict(far_fields_SI=(3, 164, 1, 6), near_fields_SI=(3, STEPS, 3, 6),
                             momentum_kg_m_s=(3, STEPS, 2, 3), lobe_dipole_C_m=(3, 300, 2, 3),
                             lobe_momentum_kg_m_s=(3, 300, 2, 2, 3),
                             fine_native_lobe_momentum_kg_m_s=(STEPS, 2, 2, 3)), "P55FE compact")
    require(np.array_equal(saved["method_names"], ["JefiPIC_20", "JefiPIC_60", "WarpX_168"])
            and np.array_equal(saved["far_t_s"], times) and np.array_equal(saved["far_point_m"], case["probes_m"])
            and np.array_equal(saved["near_t_s"], np.arange(STEPS) * dt)
            and np.array_equal(saved["near_point_m"], near)
            and np.array_equal(saved["momentum_t_s"], (np.arange(STEPS) + .5) * dt)
            and np.array_equal(saved["lobe_t_s"], data["kinematics"]["times_s"])
            and np.array_equal(saved["far_fields_SI"][0], data["reference"]["G4_FREE"]["far_aligned_SI"])
            and np.array_equal(saved["far_fields_SI"][2], data["reference"]["WARPX_FREE"]["far_aligned_SI"]),
            "Original P55FE compact clocks, probes, or reused FREE reference waves disagree")
    lobe_momentum = saved["fine_native_lobe_momentum_kg_m_s"]
    lobe_tolerance = 1024 * np.finfo(np.float64).eps * np.max(np.abs(lobe_momentum).sum(axis=1))
    require(np.max(abs(lobe_momentum.sum(axis=1)-saved["momentum_kg_m_s"][1])) <= lobe_tolerance,
            "Original P55FE lobe totals differ from its total momentum")
    return dict(field_t_s=times, point_m=saved["far_point_m"], fields_SI=saved["far_fields_SI"][1],
                near_t_s=saved["near_t_s"], near_point_m=near, near_fields_SI=saved["near_fields_SI"][1],
                momentum_t_s=saved["momentum_t_s"], momentum_kg_m_s=saved["momentum_kg_m_s"][1],
                lobe_momentum_kg_m_s=lobe_momentum, lobe_dipole_t_s=saved["lobe_t_s"],
                lobe_dipole_C_m=saved["lobe_dipole_C_m"][1],
                lobe_reconstructed_t_s=saved["lobe_t_s"],
                lobe_reconstructed_momentum_kg_m_s=saved["lobe_momentum_kg_m_s"][1])


def prefer_native_free(base, plan, audit, compact):
    key = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:20]
    run_dir = (base / FE_RUN_ROOT / f"experiment_{key}").resolve()
    receipt = run_dir / "COMPLETE.json"
    if not receipt.is_file():
        return compact, dict(mode="VERIFIED_COMPACT", previous_native_seal_path=str(receipt),
                             native_reuse_detail="Original server-native completion receipt is absent.")
    seal = json.loads(receipt.read_bytes())
    require(seal["identity"] == plan and set(seal["hashes"]) == {FE_OBS, FE_AUDIT},
            "Original P55FE server-native identity differs from the sealed archive")
    folder = (run_dir / seal["attempt"]).resolve()
    require(folder.parent == run_dir and seal["hashes"][FE_OBS] == audit["observations_sha256"],
            "Original P55FE server-native file seals disagree")
    if not (folder / FE_OBS).is_file() or not (folder / FE_AUDIT).is_file():
        return compact, dict(mode="VERIFIED_COMPACT", previous_native_seal_path=str(receipt),
                             native_reuse_detail="Original sealed native file pair is absent.")
    require(digest(folder / FE_OBS) == seal["hashes"][FE_OBS]
            and digest(folder / FE_AUDIT) == seal["hashes"][FE_AUDIT]
            and json.loads((folder / FE_AUDIT).read_bytes()) == audit,
            "Original P55FE server-native file bytes differ from the accepted seals")
    with np.load(folder / FE_OBS, allow_pickle=False) as fields:
        data = {name: fields[name] for name in fields.files}
    dt = compact["near_t_s"][1]
    require(np.array_equal(data["lobe_matched_coarse_steps"], np.arange(153, 453)),
            "Original P55FE native position-derived lobe momentum clock differs")
    data["lobe_reconstructed_t_s"] = dt * data["lobe_matched_coarse_steps"]
    check_arrays(data, dict(fields_SI=(STEPS + 1, 1, 6), counts=(STEPS + 1, 2),
                            lobe_dipole_C_m=(STEPS + 1, 2, 3)), "P55FE native")
    shared = ("point_m", "near_t_s", "near_point_m", "near_fields_SI", "momentum_t_s", "momentum_kg_m_s",
              "lobe_momentum_kg_m_s", "lobe_reconstructed_t_s", "lobe_reconstructed_momentum_kg_m_s")
    require(np.array_equal(data["field_t_s"], np.arange(STEPS + 1) * dt)
            and np.all(data["counts"] == PARTICLES)
            and np.array_equal(far_at_times(data, compact["field_t_s"]), compact["fields_SI"])
            and all(np.array_equal(data[name], compact[name]) for name in shared)
            and np.array_equal(data["lobe_dipole_C_m"][153:453], compact["lobe_dipole_C_m"])
            and all(not np.any(data[name]) for name in ("scattered_SI", "near_scattered_SI", "max_scatter_push_norm")),
            "Original P55FE native and compact observable series do not reproduce")
    data["lobe_dipole_t_s"] = data["field_t_s"]
    return data, dict(mode="VERIFIED_NATIVE_AND_COMPACT", previous_native_seal_path=str(receipt),
                      original_observables_path=str(folder / FE_OBS))


def read_pec_references(adapter, et, catalog, data):
    cfg, near, times = (data[name] for name in ("cfg", "near", "times"))
    et_scope = json.loads(et["RUN_SCOPE.json"])
    identity = data["identity"]["P55ET_identity"]
    shared = adapter.arrays(et["PLATE_MATCHED_FIELDS_MOMENTUM.npz"])
    references = {}
    point = np.asarray(cfg["probes_m"])
    require(set(et_scope["new_arms"] + et_scope["reused_arms"]) >= {"G4_PEC", "WARPX_PEC"}
            and np.array_equal(shared["far_t_s"], times) and np.array_equal(shared["far_point_m"], point),
            "P55ET original PEC arms or aligned far receiver bank are incomplete")
    for name, engine, stem in (("G4_PEC", "G4", "G4"), ("WARPX_PEC", "WARPX", "WarpX")):
        obs_name = f"{name}/OBSERVABLES.npz"
        seal = json.loads(et[f"{name}/COMPLETE.json"])
        worker = json.loads(et[f"{name}/WORKER.json"])
        require(seal["status"] == "P55ET_ARM_COMPLETE" and seal["identity"] == identity
                and seal["engine"] == engine and seal["branch"] == "PEC"
                and seal["observations_sha256"] == catalog[obs_name]
                and all(seal[key] == value for key, value in worker.items()),
                f"{name} archived completion or registered inputs differ")
        obs = adapter.arrays(et[obs_name])
        old = data["reference"][f"{engine}_FREE"]["observables"]
        shapes = {key: old[key].shape for key in ("field_t_s", "fields_SI", "momentum_t_s",
                                                 "momentum_kg_m_s", "counts", "steps", "point_m")}
        check_arrays(obs, shapes, name)
        require(all(np.array_equal(obs[k], old[k]) for k in ("steps", "point_m", "field_t_s",
                                                            "momentum_t_s", "counts")),
                f"{name} and archived matching FREE probe or clocks differ")
        receipt = seal["receipt"]
        if engine == "G4":
            method, quality = receipt["method"], receipt["quality"]
            feedback = method["first_nonzero_feedback_step_zero_based"]
            require(quality == json.loads(et[f"{name}/G4_QUALITY.json"]) and quality["passed"] is True
                    and all(quality["checks"].values())
                    and method["continuity"]["samples"] == method["history_last_committed_tick"] == 4 * STEPS
                    and method["local_updates"] == 2 * STEPS + 1 and method["surface_frames"] == STEPS
                    and method["flux"]["frames_checked"] == STEPS and method["flux"]["pass_flux_gates"] is True
                    and method["TF4"]["published_finalized_frames"] == STEPS and 0 < feedback < STEPS
                    and np.flatnonzero(obs["max_scatter_push_norm"] > 0)[0] == feedback
                    and np.array_equal(obs["near_t_s"], old["near_t_s"])
                    and np.array_equal(obs["near_point_m"], near),
                    "Original P55ET G4 PEC deposition, feedback, or surface checks disagree")
            check_arrays(obs, dict(near_fields_SI=(STEPS, 3, 6), max_scatter_push_norm=(STEPS,),
                                   surface_net_charge_C=(STEPS, 6), surface_centered_pz_C_m=(STEPS, 2),
                                   surface_integral_Kz_A_m=(STEPS,), surface_transfer_gate_ratio=(STEPS,)),
                         name)
        else:
            inputs = receipt["effective"]["registered"]
            count_gate = json.loads(et[f"{name}/WARPX_PARTICLE_COUNTS.json"])
            require(receipt["branch"] == "PEC" and receipt["native_exit_code"] == 0
                    and receipt["native"]["completed_steps"] == receipt["geometry"]["steps"] == NATIVE_STEPS
                    and receipt["geometry"]["dt_s"] == cfg["dt_s"] / 2
                    and receipt["geometry"]["grid"] == cfg["warpx_grids"][0]
                    and receipt["geometry"]["pml_cells"] == cfg["warpx_pml_cells"][0]
                    and inputs["algo.maxwell_solver"] == "ect"
                    and inputs["warpx.eb_implicit_function"].startswith("min(")
                    and receipt["observations_sha256"] == catalog[obs_name]
                    and count_gate["original_count_gate"] is True,
                    "Original P55ET WarpX PEC geometry, native clock, or particle checks disagree")
        aligned = shared[f"{stem}_PEC_total_SI"]
        inc = data["reference"][f"{engine}_FREE"]["far_aligned_SI"]
        require(np.array_equal(far_at_times(obs, times), aligned)
                and np.array_equal(aligned - inc, shared[f"{stem}_far_delta_SI"]),
                f"{name} failed to reproduce old 164-frame PEC total and PEC−FREE")
        references[name] = dict(observables=obs, far_aligned_SI=aligned, receipt=receipt, seal=seal)
    return references


def load_inputs(base, here):
    """Load and verify exact P55FE Fix1 inputs and P55ET PEC/FREE references on CPU."""
    base, here = Path(base).resolve(), Path(here).resolve()
    if base.name == "data_generation":
        base = base / V036_DIR
    fe_dir = base / REVIEW_DIR / FE_DIR
    adapter = load_fe_adapter(fe_dir)
    data = adapter.load_inputs(base, fe_dir)
    fe, catalog = read_fe_archive(here)
    plan, audit, report = check_fe_run(fe, data)
    compact = read_compact_free(adapter, fe, data)
    fine_free, native_scope = prefer_native_free(base, plan, audit, compact)
    et, et_catalog = adapter.read_archive(fe_dir, "ET")
    data["reference"].update(read_pec_references(adapter, et, et_catalog, data))
    data["reference"]["FINE_FREE"] = dict(observables=fine_free, far_aligned_SI=compact["fields_SI"], receipt=audit,
                                          sealed_archive=True, native_reuse=native_scope)
    data["identity"].update(P55FE_manifest_sha256=FE_MANIFEST_SHA256, P55FE_result_sha256=FE_RESULT_SHA256,
                            P55FE_run_identity=plan)
    data["provenance"].update(
        reused_P55FE_result_zip_sha256=FE_RESULT_SHA256,
        reused_P55FE_Fix1_manifest_sha256=FE_MANIFEST_SHA256,
        reused_fine_FREE_AUDIT_sha256=catalog[FE_AUDIT],
        reused_fine_FREE_native_observable_sha256=audit["observations_sha256"],
        reused_fine_FREE_compact_sha256=catalog[FE_ALIGNED], fine_FREE_source=native_scope,
        reused_P55ET_PEC_observable_sha256={arm: et_catalog[f"{arm}/OBSERVABLES.npz"]
                                           for arm in ("G4_PEC", "WARPX_PEC")},
        archived_20cube_PEC_feedback_start_step_zero_based=(
            data["reference"]["G4_PEC"]["receipt"]["method"]["first_nonzero_feedback_step_zero_based"]))
    data.update(fe_dir=fe_dir, plate_dir=data["et_dir"], fine_free_observables=fine_free,
                fine_free_audit=audit, fine_free_report=report,
                old_pec_comparison=json.loads(et["PLATE_COMPARISON.json"]))
    return data
