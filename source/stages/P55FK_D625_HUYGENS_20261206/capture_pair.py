"""Read WarpX native h and 2h probes on the same closed vacuum surface."""

from itertools import islice
from pathlib import Path

import numpy as np

from capture import (C_LIGHT, EXTREMA_NAMES, FIELD_ORDER, TABLE_COORD_ATOL_M,
                     _check_probe_header, _header_columns, _load_small)
from projection import surface_geometry, validate_surface


_BATCH_FRAMES = 4
_NATIVE_COLUMNS = 12
_LABELS = ("2h", "h")


def _check_ticks(rows, start, times, path):
    steps = np.arange(start, start + len(rows)).reshape((-1,) + (1,) * (rows.ndim - 2))
    expected = times.reshape(steps.shape)
    if (not np.all(rows[..., 0] == steps)
            or not np.allclose(rows[..., 1], expected, rtol=5e-13, atol=1e-24)):
        raise ValueError(f"Invalid native step/time near frame {start}: {path}")


def _check_next_row(source, clock, full_clock, path):
    """Permit an earlier compatible capture to contain the remaining native steps."""
    trailing = source.readline()
    if not trailing:
        return
    stop = len(clock)
    if stop >= len(full_clock):
        raise ValueError(f"Unexpected extra rows after the native step limit: {path}")
    row = np.fromstring(trailing, dtype=np.float64, sep=" ")
    if row.size < 2:
        raise ValueError(f"Invalid first unused row: {path}")
    _check_ticks(row[None, :], stop, full_clock[stop:stop + 1], path)


def _load_extrema(path, clock, full_clock):
    with path.open("rb") as source:
        header = _header_columns(source.readline().decode("ascii"))
        raw = b"".join(islice(source, len(clock)))
        _check_next_row(source, clock, full_clock, path)
    rows = np.fromstring(raw, dtype=np.float64, sep=" ")
    if len(header) < 8 or rows.size != len(header) * len(clock) or not np.isfinite(rows).all():
        raise ValueError(f"Incomplete or invalid particle extrema: {path}")
    rows = rows.reshape(len(clock), len(header))
    _check_ticks(rows, 0, clock, path)
    position_fields = [f"{axis}{end}(m)" for end in ("min", "max") for axis in "xyz"]
    if any(header.count(name) != 1 for name in position_fields):
        raise ValueError(f"Missing or duplicate position-extrema column: {path}")
    return rows[:, [header.index(name) for name in position_fields]]


def _enclosure(reduced, plan, clock, full_clock):
    lo = np.asarray(plan["surface_lower_m"], dtype=np.float64)
    hi = np.asarray(plan["surface_upper_m"], dtype=np.float64)
    native_h = float(plan["h_m"])
    result = {}
    for species, name in EXTREMA_NAMES.items():
        path = reduced / f"{name}.txt"
        recorded = _load_extrema(path, clock, full_clock)
        if np.any(recorded[:, :3] > recorded[:, 3:]):
            raise ValueError(f"Inverted minimum/maximum particle position: {path}")
        min_xyz = np.min(recorded[:, :3], axis=0)
        max_xyz = np.max(recorded[:, 3:], axis=0)
        clearance = min(float(np.min(min_xyz - lo)), float(np.min(hi - max_xyz)))
        between = clearance - 0.5 * C_LIGHT * plan["dt_s"]
        if clearance <= 2 * native_h or between <= native_h:
            raise ValueError(f"{species} CIC support is not enclosed by the vacuum surface: {path}")
        result[species] = {"minimum_m": min_xyz.tolist(), "maximum_m": max_xyz.tolist(),
                           "minimum_surface_clearance_m": clearance,
                           "conservative_between_frame_clearance_m": between}
    return result


def _point_order(native, expected, face, frame, path):
    tangents = [axis for axis in range(3) if axis != face // 2]
    order = np.lexsort((native[:, tangents[1]], native[:, tangents[0]]))
    if not np.allclose(native[order], expected, rtol=0.0, atol=TABLE_COORD_ATOL_M):
        raise ValueError(f"Invalid native plane sample positions at frame {frame}: {path}")
    return order


def _read_plane(path, history, face, points, clock, full_clock):
    panels = len(points)
    dst = slice(face * panels, (face + 1) * panels)
    last_coords = None
    order = None
    reordered = 0
    with path.open("rb") as source:
        _check_probe_header(source.readline().decode("ascii"), path)
        for first in range(0, len(clock), _BATCH_FRAMES):
            stop = min(first + _BATCH_FRAMES, len(clock))
            rows = (stop - first) * panels
            raw = b"".join(islice(source, rows))
            block = np.fromstring(raw, dtype=np.float64, sep=" ")
            if block.size != rows * _NATIVE_COLUMNS or not np.isfinite(block).all():
                raise ValueError(f"Incomplete/nonfinite WarpX plane data near frame {first}: {path}")
            block = block.reshape(stop - first, panels, _NATIVE_COLUMNS)
            _check_ticks(block, first, clock[first:stop], path)
            for index, frame in enumerate(block, first):
                coords = frame[:, 2:5]
                if last_coords is None or not np.array_equal(coords, last_coords):
                    new_order = _point_order(coords, points, face, index, path)
                    if order is not None and not np.array_equal(new_order, order):
                        reordered += 1
                    order = new_order
                    last_coords = coords.copy()
                history[index, dst, :] = frame[order, 5:11]
        _check_next_row(source, clock, full_clock, path)
    return reordered


def _collect_surface(reduced, destination, box, surface, clock, full_clock):
    spacing = surface["panel_h_m"]
    names = surface["names"]
    points, normals, areas, faces = surface_geometry(box, spacing)
    geometry = validate_surface(points, normals, areas, faces, box, spacing)
    per_face = surface["panel_n"] ** 2
    if (len(names) != 6 or len(set(names)) != 6 or geometry["panels"] != surface["panels_total"]
            or geometry["panel_counts"] != [per_face] * 6):
        raise ValueError("Expected six complete registered WarpX probe planes")
    raw_files = [reduced / f"{name}.txt" for name in names]
    building = destination.with_suffix(".incomplete.npy")
    changes = {}
    try:
        history = np.lib.format.open_memmap(building, mode="w+", dtype="<f8",
                                            shape=(len(clock), len(points), 6))
        try:
            for face, (name, path) in enumerate(zip(names, raw_files)):
                print(f"P55FK parse {path.name}: {len(clock)} frames x {per_face} panels", flush=True)
                changes[name] = _read_plane(path, history, face,
                                            points[face * per_face:(face + 1) * per_face], clock,
                                            full_clock)
            if np.any(history[0]):
                raise ValueError("Initial surface field disagrees with the prescribed zero mesh field")
            history.flush()
        finally:
            # An exception traceback can still own the array. Release the file
            # mapping before renaming or removing the incomplete file.
            history._mmap.close()
        building.replace(destination)
    except (Exception, KeyboardInterrupt):
        building.unlink(missing_ok=True)
        raise
    metadata = {"surface_geometry": geometry, "frames": len(clock), "face_probe_names": names,
                "panel_order_changes": changes, "raw_face_text_bytes": sum(p.stat().st_size for p in raw_files),
                "history_npy_bytes": destination.stat().st_size, "first_frame_all_zero": True}
    return {"path": destination, "times_s": clock, "points_m": points, "normals": normals,
            "areas": areas, "faces": faces, "grid_spacing_m": spacing, "metadata": metadata}


def collect_pair(folder, plan, history_dir):
    """Validate both surface histories and the D625 direct point from one native run."""
    reduced = Path(folder) / "reduced"
    history_dir = Path(history_dir)
    history_dir.mkdir(parents=True, exist_ok=True)
    full_clock = np.asarray(plan["field_t_s"], dtype=np.float64)
    clock = np.asarray(plan["capture_times_s"], dtype=np.float64)
    if (full_clock.shape != (plan["steps"] + 1,) or not 4 <= len(clock) <= len(full_clock)
            or not np.array_equal(full_clock[:len(clock)], clock)
            or not np.allclose(full_clock, np.arange(len(full_clock)) * plan["dt_s"], rtol=0.0, atol=1e-24)):
        raise ValueError("Native/probe clocks disagree with the original D625 run")

    p0 = reduced / "p0.txt"
    header, direct = _load_small(p0, full_clock)
    _check_probe_header(header, p0)
    if (direct.shape[1] != _NATIVE_COLUMNS
            or not np.allclose(direct[:, 2:5], plan["point625_m"], rtol=0.0, atol=TABLE_COORD_ATOL_M)):
        raise ValueError("The same-run direct receiver is not the original D625 point")

    number_path = reduced / "number.txt"
    _, number = _load_small(number_path, full_clock)
    if number.shape[1] != 8 or not np.all(number[:, 3:5] == plan["expect_species_count"]):
        raise ValueError("The original species count is not preserved for all recorded D625 steps")
    particle_clearance = _enclosure(reduced, plan, clock, full_clock)

    box = [plan["surface_lower_m"], plan["surface_upper_m"]]
    histories = {}
    for label in _LABELS:
        destination = history_dir / f"FACE_HISTORY_{label.upper()}.npy"
        histories[label] = _collect_surface(reduced, destination, box, plan["surfaces"][label], clock,
                                            full_clock)
    metadata = {"direct_native_frames": len(full_clock), "surface_capture_ticks": [0, len(clock) - 1],
                "field_order": list(FIELD_ORDER), "field_units": ["V/m"] * 3 + ["T"] * 3,
                "particle_support_clearance": particle_clearance, "native_particle_number_pass": True,
                "surfaces": {label: item["metadata"] for label, item in histories.items()}}
    return {"histories": histories, "field_t_s": full_clock, "direct_fields": direct[:, 5:11].copy(),
            "counts": number[:, 3:5].astype(np.int64), "metadata": metadata}
