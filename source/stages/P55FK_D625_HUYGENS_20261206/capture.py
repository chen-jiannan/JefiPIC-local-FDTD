"""Capture six closed-surface traces through WarpX 26.11 native diagnostics."""

from itertools import islice
from math import sqrt
from pathlib import Path
import re

import numpy as np

from case import face_layout


FACE_NAMES = ("fi_xlo", "fi_xhi", "fi_ylo", "fi_yhi", "fi_zlo", "fi_zhi")
EXTREMA_NAMES = {"electrons": "fi_e_bounds", "ions": "fi_i_bounds"}
FIELD_ORDER = ("Ex", "Ey", "Ez", "Bx", "By", "Bz")
TABLE_COORD_ATOL_M = 2e-14
C_LIGHT = 299792458.0
BATCH_FRAMES = 8


def add_surface_diagnostics(input_path, plan):
    """Augment the single WarpX input without changing any solver options."""
    input_path = Path(input_path)
    source = input_path.read_text(encoding="ascii")
    diagnostic_line = re.compile(r"^warpx\.reduced_diags_names\s*=\s*([^\n]+)$", re.M)
    matches = diagnostic_line.findall(source)
    if len(matches) != 1:
        raise ValueError("Expected one native reduced-diagnostics list")
    original = matches[0].split()
    new = [*FACE_NAMES, *EXTREMA_NAMES.values()]
    if not {"number", "p0"}.issubset(original) or set(new).intersection(original):
        raise ValueError("The intended direct point/count diagnostics or reserved names differ")
    source = diagnostic_line.sub("warpx.reduced_diags_names = " + " ".join(original + new), source)

    lo, hi = (np.asarray(plan[key], dtype=np.float64) for key in ("surface_lower_m", "surface_upper_m"))
    count = plan["panel_n"]
    panel_h = plan["panel_h_m"]
    if count < 2 or not np.allclose(hi - lo, count * panel_h, rtol=0.0, atol=1e-14):
        raise ValueError("WarpX plane probes require the registered square faces")
    # This version takes the radius to the corner of its square detector.
    # Place its outer points half a panel inside the integration box edges.
    radius = (count - 1) * panel_h / sqrt(2.0)
    extra = []
    for index, name in enumerate(FACE_NAMES):
        axis, side = divmod(index, 2)
        center = (hi + lo) / 2.0
        center[axis] = (lo, hi)[side][axis]
        normal = [int(idx == axis) for idx in range(3)]
        up_axis = max(idx for idx in range(3) if idx != axis)
        up = [int(idx == up_axis) for idx in range(3)]
        options = {
            "type": "FieldProbe", "probe_geometry": "Plane", "interp_order": "1",
            "intervals": "1", "path": "reduced/", "integrate": "0",
            "resolution": str(count), "detector_radius": f"{radius:.17g}",
        }
        for i, letter in enumerate("xyz"):
            options[f"{letter}_probe"] = f"{center[i]:.17g}"
            options[f"target_normal_{letter}"] = str(normal[i])
            options[f"target_up_{letter}"] = str(up[i])
        extra.extend(f"{name}.{key} = {value}" for key, value in options.items())
    for species, name in EXTREMA_NAMES.items():
        extra.extend((f"{name}.type = ParticleExtrema", f"{name}.species = {species}",
                      f"{name}.intervals = 1", f"{name}.path = reduced/"))
    # Write LF explicitly, since this input is also staged from Windows.
    input_path.write_bytes((source.rstrip("\n") + "\n" + "\n".join(extra) + "\n").encode("ascii"))


def _header_columns(header):
    return [name for _, name in re.findall(r"\[(\d+)\]([^\s]+)", header)]


def _check_probe_header(header, path):
    expected = ["step()", "time(s)"]
    expected.extend(f"part_{axis}_lev0-(m)" for axis in "xyz")
    expected.extend(f"part_{field}_lev0-({'V/m' if field[0]=='E' else 'T'})" for field in FIELD_ORDER)
    expected.append("part_S_lev0-(W/m^2)")
    if _header_columns(header) != expected:
        raise ValueError(f"Unexpected WarpX FieldProbe columns, levels or units: {path}")


def _check_clock(rows, times, path):
    steps = np.arange(len(times))
    if not np.array_equal(rows[:, 0], steps) or not np.allclose(rows[:, 1], times, atol=1e-24, rtol=5e-13):
        raise ValueError(f"Unexpected or incomplete native output clock: {path}")


def _load_small(path, times):
    with path.open("r", encoding="ascii") as source:
        header = source.readline()
        arr = np.loadtxt(source, ndmin=2)
    if arr.shape[0] != len(times) or arr.shape[1] < 2 or not np.isfinite(arr).all():
        raise ValueError(f"Malformed or nonfinite native reduced diagnostic: {path}")
    _check_clock(arr, times, path)
    return header, arr


def _check_material_coverage(folder, plan, times):
    _, number = _load_small(folder / "number.txt", times)
    expected = plan["expect_species_count"]
    if number.shape[1] != 8 or not np.all(number[:, 3:5] == expected):
        raise ValueError("Compact PEC particles were lost or the ParticleNumber layout differs")
    lo = np.asarray(plan["surface_lower_m"])
    hi = np.asarray(plan["surface_upper_m"])
    support_margin_m = 2.0 * plan["h_m"]
    metadata = {}
    for species, name in EXTREMA_NAMES.items():
        header, ext = _load_small(folder / f"{name}.txt", times)
        columns = _header_columns(header)
        keys = [f"{axis}{kind}(m)" for kind in ("min", "max") for axis in "xyz"]
        if len(columns) != ext.shape[1] or any(columns.count(key) != 1 for key in keys):
            raise ValueError(f"Native ParticleExtrema position columns differ: {species}")
        recorded = ext[:, [columns.index(key) for key in keys]]
        min_xyz = np.min(recorded[:, :3], axis=0)
        max_xyz = np.max(recorded[:, 3:], axis=0)
        minimum_clearance = min(float((min_xyz - lo).min()), float((hi - max_xyz).min()))
        if np.any(recorded[:, :3] > recorded[:, 3:]) or minimum_clearance <= support_margin_m:
            raise ValueError(f"{species} support reached the closed surface or its two-cell margin: "
                             f"{minimum_clearance:.6g} m")
        # Adjacent extrema frames plus |v|<c also certify a weaker continuous-time
        # clearance bound. The actual PIC trajectory segments are much shorter.
        between_frame_bound = minimum_clearance - 0.5 * C_LIGHT * plan["dt_s"]
        if between_frame_bound <= plan["h_m"]:
            raise ValueError(f"{species} could leave the certified CIC enclosure between recorded frames")
        metadata[species] = {"minimum_m": min_xyz.tolist(), "maximum_m": max_xyz.tolist(),
                             "minimum_surface_clearance_m": minimum_clearance,
                             "conservative_between_frame_clearance_m": between_frame_bound}
    return number[:, 3:5].astype(np.int64), metadata


def _copy_face(path, history, face_id, points, times):
    panels = len(points)
    column_count = 12
    destination = slice(face_id * panels, (face_id + 1) * panels)
    order = None
    raw_coords = None
    with path.open("rb") as source:
        _check_probe_header(source.readline().decode("ascii"), path)
        for first in range(0, len(times), BATCH_FRAMES):
            stop = min(first + BATCH_FRAMES, len(times))
            nrows = (stop - first) * panels
            raw = b"".join(islice(source, nrows))
            blocks = np.fromstring(raw, dtype=np.float64, sep=" ")
            if blocks.size != nrows * column_count or not np.isfinite(blocks).all():
                raise ValueError(f"Incomplete or nonfinite WarpX plane probe frame {first}: {path}")
            blocks = blocks.reshape(stop - first, panels, column_count)
            if (not np.all(blocks[..., 0] == np.arange(first, stop)[:, None])
                    or not np.allclose(blocks[..., 1], times[first:stop, None], atol=1e-24, rtol=5e-13)):
                raise ValueError(f"Wrong WarpX plane step/time near frame {first}: {path}")
            coords = blocks[..., 2:5]
            if order is None:
                normal_axis = face_id // 2
                tangents = [i for i in range(3) if i != normal_axis]
                # Sort by the two tangential coordinates. Each coordinate is
                # formed from one nonzero side/up contribution in WarpX.
                order = np.lexsort((coords[0, :, tangents[1]], coords[0, :, tangents[0]]))
                raw_coords = coords[0].copy()
                if not np.allclose(raw_coords[order], points, rtol=0.0, atol=TABLE_COORD_ATOL_M):
                    raise ValueError(f"WarpX plane grid differs from registered panel centers: {path}")
            if not np.allclose(coords, raw_coords, rtol=0.0, atol=TABLE_COORD_ATOL_M):
                raise ValueError(f"WarpX plane points or write order changed near frame {first}: {path}")
            history[first:stop, destination, :] = blocks[:, order, 5:11]
        if source.read(1):
            raise ValueError(f"Unexpected trailing output after the registered clock: {path}")


def collect_capture(folder, plan, history_path=None):
    """Return checked small diagnostics and a time-major FP64 surface history."""
    folder = Path(folder)
    reduced = folder / "reduced"
    history_path = Path(history_path) if history_path is not None else folder / "FACE_HISTORY.npy"
    building = history_path.with_name(history_path.name + ".incomplete.npy")
    times = np.asarray(plan["field_t_s"], dtype=np.float64)
    if (times.ndim != 1 or len(times) < 2
            or not np.allclose(times, np.arange(len(times)) * plan["dt_s"], rtol=0, atol=1e-24)):
        raise ValueError("Preflight native recording clock is invalid")
    counts, enclosure = _check_material_coverage(reduced, plan, times)
    probe = reduced / "p0.txt"
    header, direct = _load_small(probe, times)
    _check_probe_header(header, probe)
    if not np.allclose(direct[:, 2:5], plan["point072_m"], rtol=0.0, atol=TABLE_COORD_ATOL_M):
        raise ValueError("The native direct receiver is not the archived D072 point")

    points, _, _ = face_layout(plan)
    nf = plan["panel_n"] ** 2
    if points.shape != (6 * nf, 3):
        raise ValueError("Surface panel layout and six WarpX plane probes do not match")
    files = [reduced / f"{name}.txt" for name in FACE_NAMES]
    if building.exists():
        raise FileExistsError(f"An earlier surface parse did not finish: {building}")
    try:
        history = np.lib.format.open_memmap(building, mode="w+", dtype="<f8", shape=(len(times), len(points), 6))
        try:
            for idx, path in enumerate(files):
                print(f"P55FI parse {path.name}: {len(times)} x {nf} rows", flush=True)
                _copy_face(path, history, idx, points[idx * nf:(idx + 1) * nf], times)
            if np.any(history[0]):
                raise ValueError("The first closed-surface field frame must match the zero initial field")
            history.flush()
        finally:
            del history
        building.replace(history_path)
    except Exception:
        building.unlink(missing_ok=True)
        raise
    return {
        "history_path": history_path,
        "field_t_s": times,
        "direct_fields": direct[:, 5:11].copy(),
        "counts": counts,
        "metadata": {"surface_frames": int(len(times)), "panels_per_face": nf,
                     "panel_count": int(len(points)), "field_order": list(FIELD_ORDER),
                     "field_units": ["V/m"] * 3 + ["T"] * 3,
                     "face_order": list(FACE_NAMES), "native_format": "WarpX FieldProbe text",
                     "raw_face_text_bytes": sum(path.stat().st_size for path in files),
                     "history_npy_bytes": history_path.stat().st_size,
                     "particle_support_clearance": enclosure, "native_particle_number_pass": True,
                     "initial_closed_surface_total_field_is_zero": True},
    }
