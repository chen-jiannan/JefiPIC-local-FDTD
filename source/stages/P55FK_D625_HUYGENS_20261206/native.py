"""Stage and certify the expanded D625 WarpX PEC run with two face resolutions."""

from hashlib import sha256 as digest
import json
import math
from pathlib import Path
import re

import numpy as np

from case import BASE_INPUT_SHA256, load_case, read_base_input
from capture import EXTREMA_NAMES, FACE_NAMES
from projection import coverage, surface_geometry
from runtime import ResourceError, find_binary, native_log_summary, preflight, run_native, sha256


DIAGNOSTICS_KEY = "warpx.reduced_diags_names"
ORIGINAL_DIAGNOSTICS = ("momentum", "number", "p0")
DENSE_NAMES = tuple(name.replace("fi_", "fk_h_", 1) for name in FACE_NAMES)
DIAGNOSTICS_LINE = re.compile(rb"(?m)^warpx\.reduced_diags_names[ \t]*=[ \t]*[^\r\n]+$")
PHYSICS_KEYS = (
    "max_step", "amr.n_cell", "amr.max_level", "amr.max_grid_size", "amr.blocking_factor",
    "geometry.prob_lo", "geometry.prob_hi", "warpx.const_dt", "algo.maxwell_solver",
    "algo.current_deposition", "algo.field_gathering", "algo.particle_pusher", "algo.particle_shape",
    "warpx.pml_ncell", "warpx.do_pml_in_domain", "amrex.the_arena_init_size", "warpx.eb_implicit_function",
    "boundary.field_lo", "boundary.field_hi", "boundary.particle_lo", "boundary.particle_hi",
    "boundary.particle_eb", "particles.species_names", "particles.E_ext_particle_init_style",
    "particles.Ex_external_particle_function(x,y,z,t)",
    "particles.Ey_external_particle_function(x,y,z,t)",
    "particles.Ez_external_particle_function(x,y,z,t)",
    "p0.type", "p0.interp_order", "p0.intervals", "p0.x_probe", "p0.y_probe", "p0.z_probe",
)


def make_plan():
    """Keep the compact test's physical surface and restore the original expanded domain."""
    plan = load_case()
    source = plan["original_D625_domain_m"]
    grid = plan["original_D625_grid"]
    with np.errstate(invalid="raise"):
        np.testing.assert_allclose((np.asarray(source[1]) - source[0]) / grid,
                                   plan["h_m"], rtol=1e-14, atol=0.0)
    base = _assignments(read_base_input())
    steps = int(base["max_step"])
    if steps != 3062 or list(map(int, base["amr.n_cell"].split())) != grid:
        raise ValueError("D625 expanded native grid and stop clock differ from the archive")
    dt = plan["dt_s"]
    full_clock = np.arange(steps + 1) * dt
    receiver = np.array(plan["point625_m"])
    np.testing.assert_array_equal(receiver, [float(base[f"p0.{axis}_probe"]) for axis in "xyz"])
    if np.any(receiver <= np.array(source[0]) + plan["h_m"]) or np.any(
            receiver >= np.array(source[1]) - plan["h_m"]):
        raise ValueError("Original D625 direct point must be inside the expanded vacuum cell")
    if np.asarray(plan["times625_s"])[-1] > full_clock[-1]:
        raise ValueError("Original D625 receiver window outlasts the native run")
    bounds = [plan["surface_lower_m"], plan["surface_upper_m"]]
    if not (np.all(np.asarray(bounds[0]) > np.asarray(source[0]) + 4 * plan["h_m"])
            and np.all(np.asarray(bounds[1]) < np.asarray(source[1]) - 4 * plan["h_m"])):
        raise ValueError("The unchanged closed surface must have a vacuum-cell guard")
    surfaces = {}
    for label, names, spacing, n in (
            ("h", DENSE_NAMES, plan["h_m"], 2 * plan["panel_n"]),
            ("2h", FACE_NAMES, plan["panel_h_m"], plan["panel_n"])):
        points, _, _, _ = surface_geometry(bounds, spacing)
        if n < 2 or len(points) != 6 * n * n:
            raise ValueError(f"Incomplete midpoint tiling for D625 surface {label}")
        surfaces[label] = {
            "panel_n": n, "panel_h_m": spacing, "panels_total": len(points), "names": list(names),
            "causal_support": {mode: coverage(full_clock, receiver, plan["times625_s"], points,
                                               interpolation=mode) for mode in ("cubic", "linear")},
        }
    capture_end = max(item["inclusive_ticks"][1] for surface in surfaces.values()
                      for item in surface["causal_support"].values()) + 2
    if capture_end >= steps:
        raise ValueError("Retarded D625 capture has no original native right-hand margin")
    clock = full_clock[:capture_end + 1]
    start_up_bytes = sum(surface["panels_total"] for surface in surfaces.values()) * len(clock) * (288 + 48)
    plan.update(case_id="P55FK:D625_EXPANDED_ONLINE_PEC", grid=grid, domain_m=source,
                crop_z_lower_offset_cells=0, steps=steps, field_t_s=full_clock.tolist(),
                capture_times_s=clock.tolist(), capture_last_step=capture_end, surfaces=surfaces,
                expected_disk_min_GiB=math.ceil(start_up_bytes / 2**30 + 1))
    return plan


def _added_options(plan):
    lower = np.asarray(plan["surface_lower_m"], dtype=np.float64)
    upper = np.asarray(plan["surface_upper_m"], dtype=np.float64)
    options = {}
    intervals = f"0:{plan['capture_last_step']}:1"
    for surface in plan["surfaces"].values():
        count = surface["panel_n"]
        spacing = surface["panel_h_m"]
        # WarpX defines the detector radius to a corner of the square of sample centers.
        radius = (count - 1) * spacing / math.sqrt(2.0)
        for index, name in enumerate(surface["names"]):
            axis, side = divmod(index, 2)
            center = (lower + upper) / 2.0
            center[axis] = (lower, upper)[side][axis]
            up = max(i for i in range(3) if i != axis)
            diagnostic = dict(type="FieldProbe", probe_geometry="Plane", interp_order="1", path="reduced/",
                              intervals=intervals, integrate="0", resolution=str(count),
                              detector_radius=f"{radius:.17g}")
            for component, letter in enumerate("xyz"):
                diagnostic[f"{letter}_probe"] = f"{center[component]:.17g}"
                diagnostic[f"target_normal_{letter}"] = str(int(component == axis))
                diagnostic[f"target_up_{letter}"] = str(int(component == up))
            options[name] = diagnostic
    for species, name in EXTREMA_NAMES.items():
        options[name] = dict(type="ParticleExtrema", species=species, intervals=intervals, path="reduced/")
    return options


def render_inputs(plan):
    """Add diagnostic options without rewriting any of the frozen physics or particle text."""
    original = read_base_input()
    matches = DIAGNOSTICS_LINE.findall(original)
    if len(matches) != 1 or tuple(matches[0].split(b"=", 1)[1].decode("ascii").split()) != ORIGINAL_DIAGNOSTICS:
        raise ValueError("Unexpected reduced diagnostic list in the frozen D625 input")
    options = _added_options(plan)
    names = " ".join(ORIGINAL_DIAGNOSTICS + tuple(options))
    top = DIAGNOSTICS_LINE.sub(f"{DIAGNOSTICS_KEY} = {names}".encode("ascii"), original, count=1)
    extras = "".join(f"{name}.{key} = {value}\n" for name, diagnostic in options.items()
                     for key, value in diagnostic.items()).encode("ascii")
    return top + extras


def stage_inputs(path, plan):
    raw = render_inputs(plan)
    verify_diagnostic_input(raw, plan)
    Path(path).write_bytes(raw)
    return digest(raw).hexdigest()


def _assignments(data):
    # Injection lists contain continuation lines. Only explicit ParmParse assignments are relevant.
    lines = re.finditer(rb"(?m)^([A-Za-z0-9_.(),]+)[ \t]*=[ \t]*([^\r\n]*)", data)
    result = {}
    for line in lines:
        key, value = (item.decode("ascii") for item in line.groups())
        if key in result:
            raise ValueError(f"Repeated WarpX input setting: {key}")
        result[key] = value.split("#", 1)[0].strip().strip('"').strip()
    return result


def _same_option(expected, actual, key):
    if actual is not None and ("".join(expected.split()) == "".join(actual.split()) or
                               (key.endswith(".path") and expected.rstrip("/") == actual.rstrip("/"))):
        return
    try:
        left = np.asarray(expected.split(), dtype=float)
        right = np.asarray(actual.split(), dtype=float) if actual is not None else np.empty(0)
        if left.shape == right.shape and np.allclose(left, right, rtol=1e-13, atol=1e-24):
            return
    except ValueError:
        pass
    raise ValueError(f"Input option {key} differs from the fixed D625 case")


def _verify_options(actual, plan):
    options = _added_options(plan)
    names = actual.get(DIAGNOSTICS_KEY, "").split()
    if len(names) != len(ORIGINAL_DIAGNOSTICS) + len(options) or set(names) != set(ORIGINAL_DIAGNOSTICS) | set(options):
        raise ValueError("Native D625 input does not include both complete six-face diagnostic sets")
    schedules = set()
    for name, diagnostic in options.items():
        for key, expected in diagnostic.items():
            actual_key = f"{name}.{key}"
            value = actual.get(actual_key)
            if key == "intervals":
                if value not in ("1", expected, expected.removesuffix(":1")):
                    raise ValueError(f"Diagnostic schedule does not cover every required frame: {actual_key}")
                schedules.add(value == "1")
            else:
                _same_option(expected, value, actual_key)
    if len(schedules) != 1:
        raise ValueError("Native face and particle-extrema diagnostics use incompatible recording windows")
    return schedules.pop()


def verify_diagnostic_input(raw, plan):
    """Check exact archived physics after stripping the two added diagnostic layouts."""
    if not isinstance(raw, bytes):
        raise TypeError("Native WarpX input must be bytes")
    full_history = _verify_options(_assignments(raw), plan)
    original_line = f"{DIAGNOSTICS_KEY} = {' '.join(ORIGINAL_DIAGNOSTICS)}".encode("ascii")
    restored = DIAGNOSTICS_LINE.sub(original_line, raw, count=1)
    prefixes = tuple(f"{name}.".encode("ascii") for name in _added_options(plan))
    restored = b"".join(line for line in restored.splitlines(keepends=True) if not line.startswith(prefixes))
    if digest(restored).hexdigest() != BASE_INPUT_SHA256:
        raise ValueError("Original D625 input is not exactly recoverable after stripping only added diagnostics")
    return full_history


def check_resources(root, directory, plan, staged_path):
    """Check the actual H100 capacity on the selected card only when a new run is needed."""
    binary = find_binary(Path(root), plan["executable_sha256"])
    verify_diagnostic_input(Path(staged_path).read_bytes(), plan)
    original_peak = plan["baseline"]["WarpX_extended"]["sampled_GPU_process_peak_GiB"]
    minimum_free = max(42.0, original_peak + 1.0)
    device = preflight(Path(directory), plan["expected_disk_min_GiB"], minimum_free)
    if not device["resources_pass"]:
        raise ResourceError(
            f"D625 expanded WarpX needs {minimum_free:.1f} GiB free on selected H100 "
            f"(observed {device['gpu']['free_GiB']:.2f}), {plan['expected_disk_min_GiB']} GiB free disk "
            f"(observed {device['available_disk_GiB']:.2f}), and {device['min_host_GiB']:.0f} GiB host RAM "
            f"(observed {device['available_host_GiB']:.2f})."
        )
    return binary, device


def audit_reusable(folder, plan):
    """Verify original physics, native diagnostics and exact completion before any archived replay."""
    folder = Path(folder)
    incoming = (folder / "inputs").read_bytes()
    full_history = verify_diagnostic_input(incoming, plan)
    intended = _assignments(incoming)
    used_path = folder / "warpx_used_inputs"
    used = _assignments(used_path.read_bytes())
    if _verify_options(used, plan) != full_history:
        raise ValueError("WarpX effective diagnostic schedules differ from the staged inputs")
    for key in PHYSICS_KEYS:
        _same_option(intended[key], used.get(key), key)
    log_path = folder / "run.log"
    runtime_path = folder / "NATIVE_RUNTIME.json"
    runtime = (json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.is_file()
               else {"own_activity_observed": False, "process_GPU_MiB_samples": [], "exit_code": None})
    if runtime.get("exit_code") not in (0, None):
        raise ValueError("Native CUDA process exited unsuccessfully")
    audit = native_log_summary(log_path, plan["grid"], plan["h_m"], plan["dt_s"], plan["steps"], runtime)
    audit.pop("main_arena_allocated_peak_GiB", None)
    diagnostics = ORIGINAL_DIAGNOSTICS + tuple(_added_options(plan))
    files = {name: folder / "reduced" / f"{name}.txt" for name in diagnostics}
    sizes = {name: path.stat().st_size for name, path in files.items()}
    if not all(sizes.values()):
        raise ValueError("Some expected native diagnostic files are empty")
    audit.update(full_diagnostic_history=full_history,
                 input_sha256=digest(incoming).hexdigest(),
                 base_input_sha256=BASE_INPUT_SHA256,
                 used_input_sha256=sha256(used_path),
                 run_log_sha256=sha256(log_path),
                 native_runtime_sha256=sha256(runtime_path) if runtime_path.is_file() else None,
                 native_diagnostic_bytes=sizes)
    return runtime, audit


def launch(binary, directory, pre, plan):
    """Run and then certify the single original expanded PEC branch staged by the controller."""
    directory = Path(directory)
    if (directory / "inputs").read_bytes() != render_inputs(plan):
        raise ValueError("The staged new WarpX run does not use the exact planned D625 input")
    run_native(binary, directory, pre)
    return audit_reusable(directory, plan)
