"""Audit a 625 mm WarpX finite-distance projection against its own direct probe."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from archive import find_native_archive
from capture_pair import collect_pair
from case import BASE_INPUT_SHA256, EXE_SHA256, load_references
from metrics import waveform_metrics
from native import audit_reusable, check_resources, launch, make_plan, stage_inputs
from projection import coverage, project, surface_geometry
from runtime import PILOT, ResourceError, save_json, sha256


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = PILOT / "p55fk_d625_huygens"
RESULT_ZIP = "P55FK_D625_HUYGENS_RESULTS.zip"
COMPACT_HASH = "e0a039d93c3e88cf7ddf3233ec66924f58658d707ba1505975bf3c101d84a05b"
LABELS = ("2h", "h")
TARGET = 0.05


class EvidenceConflict(RuntimeError):
    """Reusable evidence requires attention before another native run."""


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_release():
    index = HERE / "MANIFEST.json"
    for name, digest in read_json(index)["files"].items():
        if sha256(HERE / name) != digest:
            raise ValueError(f"P55FK release hash differs: {name}")
    return sha256(index)


@contextmanager
def exclusive(experiment):
    import fcntl

    experiment.mkdir(parents=True, exist_ok=True)
    with (experiment / ".native.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise EvidenceConflict(f"P55FK already active: {experiment}") from error
        yield


def compact_reference(times, receiver, archived):
    origin = HERE / "evidence/P55FI_COMPACT_WARPX_HUYGENS_RESULTS.zip"
    if sha256(origin) != COMPACT_HASH:
        raise ValueError("The pinned P55FI compact capture archive differs")
    with ZipFile(origin) as bundle:
        with np.load(BytesIO(bundle.read("MATCHED_FIELDS.npz")), allow_pickle=False) as arrays:
            if (not np.array_equal(arrays["D625_t_s"], times)
                    or not np.array_equal(arrays["D625_point_m"], receiver)
                    or not np.array_equal(arrays["D625_WarpX_extended"], archived)):
                raise ValueError("P55FI compact and P55EV expanded receivers or waveforms do not match")
            return arrays["D625_compact_huygens"]


def registered_inputs(report):
    plan = make_plan()
    reference = load_references()
    times = np.asarray(reference["times625_s"])
    receiver = np.asarray(reference["point625_m"])
    plan_clock = np.asarray(plan["capture_times_s"])
    box = [plan["surface_lower_m"], plan["surface_upper_m"]]
    cover = {}
    for label in LABELS:
        points, *_ = surface_geometry(box, plan["surfaces"][label]["panel_h_m"])
        cover[label] = coverage(plan_clock, receiver, times, points, interpolation="cubic")
    staged = report / "inputs"
    digest = stage_inputs(staged, plan)
    save_json(report / "PLAN.json", {
        "case_id": reference["origins"]["d625_original_case"]["case_id"],
        "expanded_grid": plan["grid"], "expanded_domain_m": plan["domain_m"],
        "native_steps": plan["steps"], "dt_s": plan["dt_s"],
        "physics_input_sha256": BASE_INPUT_SHA256, "staged_input_sha256": digest,
        "warpx_executable_sha256": EXE_SHA256,
        "receiver_m": receiver.tolist(), "receive_frames": len(times),
        "receive_window_s": times[[0, -1]].tolist(), "surface_bounds_m": box,
        "first_and_last_saved_surface_ticks": [0, len(plan_clock) - 1],
        "surfaces": plan["surfaces"], "causal_stencils": cover,
    })
    references = {"archived_direct": reference["warpx625"], "JefiPIC_G4": reference["jefi625"],
                  "compact_2h": compact_reference(times, receiver, reference["warpx625"])}
    return plan, staged, digest, times, receiver, cover, references


def own_archive(experiment, plan, digest):
    completed = []
    for folder in sorted(experiment.glob("native_*")):
        receipt = folder / "NATIVE_RUNTIME.json"
        log = folder / "run.log"
        if receipt.is_file():
            finished = read_json(receipt).get("exit_code") == 0
        else:
            final_step = f"STEP {plan['steps']} ends."
            native_log = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
            finished = final_step in native_log and "finalized" in native_log
        if finished:
            completed.append(folder)
    if len(completed) > 1:
        raise EvidenceConflict("More than one successful P55FK native attempt exists")
    if not completed:
        return None, None
    candidate = completed[0]
    if sha256(candidate / "inputs") != digest:
        raise EvidenceConflict("P55FK retained native input differs from the newly staged input")
    try:
        _, evidence = audit_reusable(candidate, plan)
    except (OSError, ValueError, RuntimeError) as error:
        raise EvidenceConflict(f"Completed P55FK native archive needs review: {error}") from error
    return candidate, evidence


def choose_archive(root, experiment, plan, digest, explicit):
    if explicit is None:
        native, evidence = own_archive(experiment, plan, digest)
        if native is not None:
            return native, {"status": "REUSE_COMPLETED_P55FK", "selected": str(native),
                            "native_audit": evidence, "safe_for_new_run": False}
    return find_native_archive(root, lambda folder: audit_reusable(folder, plan), explicit)


def match_direct(times, clock, native_fields):
    if (native_fields.shape != (len(clock), 6) or not np.isfinite(native_fields).all()
            or times[0] < clock[0] or times[-1] >= clock[-1]):
        raise ValueError("The native 625 mm probe does not cover the registered receive clock")
    right = np.searchsorted(clock, times, side="right")
    left = right - 1
    blend = ((times - clock[left]) / (clock[right] - clock[left]))[:, None]
    return native_fields[left] + blend * (native_fields[right] - native_fields[left])


def analyze(report, experiment, native, plan, times, receiver, expected_coverage, references):
    captures = plan["surfaces"]
    scratch_bytes = len(plan["capture_times_s"]) * 48 * sum(captures[key]["panels_total"] for key in LABELS)
    if shutil.disk_usage(experiment).free < scratch_bytes + 2**30:
        raise ResourceError(f"FP64 surface conversion needs {scratch_bytes / 2**30 + 1:.2f} GiB of local scratch")
    with TemporaryDirectory(prefix="capture_", dir=experiment) as scratch:
        parsed = collect_pair(native, plan, Path(scratch))
        direct = match_direct(times, np.asarray(parsed["field_t_s"]), parsed["direct_fields"])
        projected = {}
        for label in LABELS:
            item = parsed["histories"][label]
            history = np.load(item["path"], mmap_mode="r", allow_pickle=False)
            projected[label], causal = project(history, item["times_s"], item["points_m"],
                                               item["normals"], item["areas"], receiver, times,
                                               interpolation="cubic")
            if causal["inclusive_ticks"] != expected_coverage[label]["inclusive_ticks"]:
                raise ValueError(f"Retarded coverage changed while reading {label} capture")
            del history
    direct_comparisons = {label: waveform_metrics(projected[label], direct, times) for label in LABELS}
    pair_delta = waveform_metrics(projected["h"], projected["2h"], times)
    archived_delta = waveform_metrics(direct, references["archived_direct"], times)
    indicators = {}
    for key in ("E", "Ez"):
        coarse, fine = [direct_comparisons[label][key]["relative_L2"] for label in LABELS]
        indicators[key] = {
            "2h_relative_L2_vs_same_run_direct": coarse,
            "h_relative_L2_vs_same_run_direct": fine,
            "coarse_minus_fine_relative_L2": coarse - fine if coarse is not None and fine is not None else None,
            "closer_to_same_run_direct_with_h": fine < coarse if coarse is not None and fine is not None else None,
            "h_vs_2h_relative_L2_normalized_by_2h": pair_delta[key]["relative_L2"],
            "h_minus_2h_RMS_SI": pair_delta[key]["absolute_RMS_difference_SI"],
        }
        if coarse is not None and fine is not None:
            change = pair_delta[key]["relative_L2"]
            print(f"P55FK {key} against same-run D625 direct: 2h={100*coarse:.6f}% h={100*fine:.6f}%"
                  + (f"  h-vs-2h={100*change:.6f}%" if change is not None else ""), flush=True)

    compact = references["compact_2h"]
    report_data = {
        "status": "D625_SAME_RUN_PROJECTION_MEASURED",
        "metric_scope": "Unfiltered relative L2 in the original 164-frame D625 receiver window.",
        "projection": "Finite-distance six-face integral with frozen P55FI cubic retarded interpolation.",
        "relative_L2_target_E_and_Ez_each": TARGET,
        "gates_against_same_run_direct": {
            label: direct_comparisons[label]["E_Ez_each_below_5percent"] for label in LABELS
        },
        "sampling_refinement": indicators,
        "sampling_scope": "Two densities on the same physical surface test sensitivity to its discrete sampling and midpoint integration.",
        "capture": parsed["metadata"],
        "causal_stencils": expected_coverage,
        "projection_vs_same_run_direct": direct_comparisons,
        "same_run_direct_vs_P55EV_direct": archived_delta,
        "archived_JefiPIC_G4_vs_same_run_direct": waveform_metrics(references["JefiPIC_G4"], direct, times),
        "domain_control_2h": {
            "compact_projection_vs_same_run_expanded_direct": waveform_metrics(compact, direct, times),
            "compact_projection_vs_expanded_projection": waveform_metrics(compact, projected["2h"], times),
            "expanded_projection_vs_same_run_expanded_direct": direct_comparisons["2h"],
        },
    }
    np.savez_compressed(report / "MATCHED_FIELDS.npz", D625_t_s=times, D625_point_m=receiver,
                        WarpX_expanded_same_run_direct=direct, WarpX_P55EV_direct=references["archived_direct"],
                        WarpX_P55FI_compact_2h=compact, WarpX_expanded_cubic_2h=projected["2h"],
                        WarpX_expanded_cubic_h=projected["h"], JefiPIC_G4=references["JefiPIC_G4"])
    save_json(report / "PROJECTION_REPORT.json", report_data)
    return report_data["gates_against_same_run_direct"]


def write_zip(report, native):
    output = report / RESULT_ZIP
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
        for name in ("RUN_SCOPE.json", "PLAN.json", "ARCHIVE_AUDIT.json", "RESOURCES.json",
                     "NATIVE_AUDIT.json", "PROJECTION_REPORT.json", "MATCHED_FIELDS.npz", "ERROR.txt"):
            file = report / name
            if file.is_file():
                bundle.write(file, name)
        if native is not None:
            for name in ("run.log", "NATIVE_RUNTIME.json"):
                file = native / name
                if file.is_file():
                    bundle.write(file, f"WARPX/{name}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="audit archived candidates and the registered plan")
    mode.add_argument("--run", action="store_true", help="reuse a full capture, otherwise launch one WarpX PEC arm")
    parser.add_argument("--reuse-native", type=Path, help="audit this existing expanded native capture directory")
    args = parser.parse_args()
    started = perf_counter()
    output = ROOT / RESULTS
    report = output / ("report_" + stamp())
    report.mkdir(parents=True)
    scope = {"new_WarpX_PEC_runs": 0, "new_WarpX_FREE_runs": 0, "new_JefiPIC_runs": 0}
    native = None
    try:
        scope["manifest_sha256"] = verify_release()
        plan, staged, digest, times, receiver, causal, references = registered_inputs(report)
        experiment = output / ("experiment_" + digest[:20])
        with exclusive(experiment):
            native, archive = choose_archive(ROOT, experiment, plan, digest, args.reuse_native)
            save_json(report / "ARCHIVE_AUDIT.json", archive)
            print(f"P55FK archive: {archive['status']}", flush=True)
            scope["native_reused"] = native is not None
            if native is None and not archive["safe_for_new_run"]:
                raise EvidenceConflict("Candidate archive requires review. Read ARCHIVE_AUDIT.json.")
            if args.check:
                scope["status"], code = "ARCHIVE_PREFLIGHT_COMPLETE", 0
            else:
                if native is None:
                    binary, device = check_resources(ROOT, experiment, plan, staged)
                    save_json(report / "RESOURCES.json", device)
                    if not device["resources_pass"]:
                        raise ResourceError("Insufficient resources for expanded WarpX and its two surface captures")
                    native = experiment / ("native_" + stamp())
                    native.mkdir()
                    shutil.copyfile(staged, native / "inputs")
                    scope["new_WarpX_PEC_runs"] = 1
                    print(f"P55FK starting one expanded PEC. Native output: {native}", flush=True)
                    _, audit = launch(binary, native, device, plan)
                else:
                    _, audit = audit_reusable(native, plan)
                save_json(report / "NATIVE_AUDIT.json", audit)
                scope["native_directory"] = str(native)
                gates = analyze(report, experiment, native, plan, times, receiver, causal, references)
                scope["projection_gates"] = gates
                scope["status"] = "D625_SAME_RUN_PROJECTION_MEASURED"
                code = 0 if gates["h"] else 3
    except (Exception, KeyboardInterrupt) as error:
        scope["error"] = str(error)
        trace = traceback.format_exc()
        (report / "ERROR.txt").write_text(trace, encoding="utf-8")
        print(trace, flush=True)
        if isinstance(error, EvidenceConflict):
            scope["status"], code = "ARCHIVE_OR_ACTIVE_CONFLICT", 5
        elif isinstance(error, ResourceError):
            scope["status"], code = "RESOURCE_BLOCKED", 4
        else:
            scope["status"], code = "INPUT_OR_EXECUTION_FAILURE", 2
    scope.update(execution_exit_code=code, elapsed_s=perf_counter() - started)
    save_json(report / "RUN_SCOPE.json", scope)
    result = write_zip(report, native)
    print(f"{scope['status']}\nRESULT_ZIP: {result}\nPYTHON_EXIT_CODE: {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
