"""Frozen P55EV D625 source, compact grid and archived waveform references."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import gzip
import json
import math
import re

import numpy as np


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
C = 299792458.0
BASE_INPUT_SHA256 = "27759f7a153f1e6a134f0b858b7c47d64d3869175ffcb7583b2460c2d9e50e9f"
EXE_SHA256 = "7f8e77e3e9e158a3d94ebf511cba0d8803385d8b3cd44cde3d85ebcf187ae773"
EVIDENCE_PINS = {
    "D625_INPUT_REPRODUCED.gz": "d193eb1f51bdbbdf47c52e616d43f296b8daf4523ea9da656db6c91737331b68",
    "D625_MATCHED_FIELDS.npz": "6a10053fdca4eb7da430ec6fc1711efac4ea679c017ac57a29d51d05d270cc3d",
    "D072_WINDOW.npy": "4f6c9f1dcd8b4b4cdaaffef2ae07ad84ad2f01d74f729481103372bb36826397",
    "ORIGINS.json": "12f20484049d419f2da5013519c185ccdd92ce0ba2907c7c55bed7bec4192931",
}
GRID = (168, 168, 336)
CROP_Z_LOWER_M = -0.10
SURFACE_EDGE_LO = (21, 21, 180)
SURFACE_EDGE_HI = (147, 147, 306)
PANEL_H_FACTOR = 2


def _read(name):
    data = (EVIDENCE / name).read_bytes()
    if sha256(data).hexdigest() != EVIDENCE_PINS[name]:
        raise ValueError(f"Frozen evidence checksum differs: {name}")
    return data


def read_base_input():
    """Return the immutable byte stream reproduced from P55EV's source inputs."""
    data = gzip.decompress(_read("D625_INPUT_REPRODUCED.gz"))
    if sha256(data).hexdigest() != BASE_INPUT_SHA256:
        raise ValueError("Regenerated D625 native input differs from the sealed P55EV input")
    return data


def load_references():
    """Return the untouched archived 625 mm waveforms and 72 mm evaluation clock."""
    with np.load(BytesIO(_read("D625_MATCHED_FIELDS.npz")), allow_pickle=False) as data:
        far = {key: data[key] for key in data.files}
    near_clock = np.load(BytesIO(_read("D072_WINDOW.npy")), allow_pickle=False)
    meta = json.loads(_read("ORIGINS.json"))
    if (
        meta["d625_original_input_sha256"] != BASE_INPUT_SHA256
        or meta["d625_executable_sha256"] != EXE_SHA256
        or not np.all(far["count_preserving_frames"])
        or not np.array_equal(far["point_m"], meta["d625_original_case"]["probes_m"])
    ):
        raise ValueError("Archived D625 configuration, clock or count evidence is inconsistent")
    if (
        len(far["time_s"]) != 164
        or near_clock.shape != (164,)
        or any(far[key].shape != (164, 1, 6) or not np.isfinite(far[key]).all()
               for key in ("G4_total_SI", "WarpX_total_SI"))
    ):
        raise ValueError("Archived waveform data are malformed")
    if not np.isfinite(near_clock).all() or not np.isfinite(far["time_s"]).all():
        raise ValueError("Archived receiver clock is nonfinite")
    if np.any(np.diff(near_clock) <= 0) or np.any(np.diff(far["time_s"]) <= 0):
        raise ValueError("Archived receiver clocks must strictly increase")
    return {
        "times072_s": near_clock,
        "point072_m": np.array(meta["d072_point_m"], dtype=np.float64),
        "times625_s": far["time_s"],
        "point625_m": far["point_m"][0],
        "jefi625": far["G4_total_SI"][:, 0],
        "warpx625": far["WarpX_total_SI"][:, 0],
        "origins": meta,
    }


def _retarded_bounds(lower, upper, receiver, clock):
    # The nearest point on the closed surface is the clamped point because the
    # receivers are exterior. The farthest point is a corner.
    nearest = np.linalg.norm(receiver - np.clip(receiver, lower, upper))
    farthest = np.linalg.norm(np.maximum(abs(receiver - lower), abs(receiver - upper)))
    return [float(clock[0] - farthest / C), float(clock[-1] - nearest / C)]


def load_case():
    """Build a JSON-ready plan without allocating source or solver arrays."""
    reference = load_references()
    meta = reference["origins"]
    source = meta["d625_original_case"]
    domain = np.array(source["domain_m"], dtype=np.float64)
    old_lower = domain[0].copy()
    domain[0, 2] = CROP_Z_LOWER_M
    h = float((domain[1, 0] - domain[0, 0]) / GRID[0])
    dt = float(source["dt_s"])
    pml = int(source["warpx_pml_cells"][0])
    blocking = int(source["warpx_blocking_factor"])
    grid = np.array(GRID)
    if np.any(grid % blocking) or C * dt >= h / math.sqrt(3.0):
        raise ValueError("Compact grid lies outside the pinned WarpX blocking or CFL limits")
    np.testing.assert_allclose((domain[1] - domain[0]) / grid, h, rtol=1e-14, atol=0)
    z_offset = (domain[0, 2] - old_lower[2]) / h
    if not math.isclose(z_offset, source["warpx_grids"][0][2] - GRID[2], abs_tol=1e-9, rel_tol=0):
        raise ValueError("The compact domain must retain the exact archived Yee lattice alignment")

    lower = domain[0] + h * np.asarray(SURFACE_EDGE_LO)
    upper = domain[0] + h * np.asarray(SURFACE_EDGE_HI)
    if not (np.all(lower > domain[0] + 4 * h) and np.all(upper < domain[1] - 4 * h)):
        raise ValueError("The Huygens surface needs an interior Yee-cell guard")
    panels = (np.asarray(SURFACE_EDGE_HI) - np.asarray(SURFACE_EDGE_LO)) // PANEL_H_FACTOR
    if not np.all(panels == panels[0]) or np.any((np.asarray(SURFACE_EDGE_HI) - SURFACE_EDGE_LO) % PANEL_H_FACTOR):
        raise ValueError("The square face subgrids must cover a closed cube without area gaps")
    pec = np.array(source["box_m"])
    center_indices = (pec - domain[0]) / h
    np.testing.assert_allclose(center_indices, np.rint(center_indices), rtol=0, atol=1e-10)
    pc_m = np.array(meta["d625_initial_particle_bounds_m"])
    if (np.any(np.minimum(pec[0], pc_m[0]) <= lower + 2 * h)
            or np.any(np.maximum(pec[1], pc_m[1]) >= upper - 2 * h)):
        raise ValueError("The surface must enclose both the PEC and every initial particle")
    direct = reference["point072_m"]
    if (np.any(direct <= domain[0] + h) or np.any(direct >= domain[1] - h)):
        raise ValueError("The direct 72 mm FieldProbe is not safely inside the compact grid")
    retarded = {}
    for tag in ("072", "625"):
        receiver = reference[f"point{tag}_m"]
        if np.all((receiver >= lower) & (receiver <= upper)):
            raise ValueError(f"D{tag} must lie outside the projection surface")
        retarded[f"D{tag}"] = _retarded_bounds(lower, upper, receiver, reference[f"times{tag}_s"])

    last_projection = max(bounds[1] for bounds in retarded.values())
    # Preserve a full derivative/interpolation halo. The farther projection
    # does not set the run length; the D072 direct observation does.
    steps = max(
        math.ceil(reference["times072_s"][-1] / dt),
        math.ceil(last_projection / dt) + 2,
    )
    if steps != 778:
        raise ValueError("The registered D072/D625 windows no longer fit the planned 778-step run")
    clock = np.arange(steps + 1) * dt
    if reference["times072_s"][-1] >= clock[-1] or last_projection >= clock[-2]:
        raise ValueError("The direct clock or the retarded histories require extrapolation")
    return {
        "case_id": "P55FI:D072_DIRECT_D625_PROJECTED:COMPACT_CUBOID_ONLINE_PEC",
        "branch": "PEC",
        "grid": grid.tolist(),
        "domain_m": domain.tolist(),
        "original_D625_grid": source["warpx_grids"][0],
        "original_D625_domain_m": source["domain_m"],
        "crop_z_lower_offset_cells": int(round(z_offset)),
        "pec_box_m": source["box_m"],
        "h_m": h,
        "dt_s": dt,
        "pml_cells": pml,
        "pml_thickness_m": h * pml,
        "blocking_factor": blocking,
        "arena_bytes": int(meta["d625_arena_bytes"]),
        "steps": steps,
        "expect_species_count": int(source["particles_per_species"]),
        "initial_weight": float(source["macro_weight"]),
        "surface_lower_m": lower.tolist(),
        "surface_upper_m": upper.tolist(),
        "surface_edge_lo_index": list(SURFACE_EDGE_LO),
        "surface_edge_hi_index": list(SURFACE_EDGE_HI),
        "panel_n": int(panels[0]),
        "panel_h_m": h * PANEL_H_FACTOR,
        "panels_total": int(6 * panels[0]**2),
        "retarded_surface_bounds_s": retarded,
        "field_t_s": clock.tolist(),
        "times072_s": reference["times072_s"].tolist(),
        "times625_s": reference["times625_s"].tolist(),
        "point072_m": direct.tolist(),
        "point625_m": reference["point625_m"].tolist(),
        "executable_sha256": EXE_SHA256,
        "original_input_sha256": BASE_INPUT_SHA256,
        "baseline": meta["d625_pair"],
    }


def face_layout(plan):
    """Return centers and outward normals by (x-/x+/y-/y+/z-/z+) then C order."""
    lower = np.asarray(plan["surface_lower_m"])
    upper = np.asarray(plan["surface_upper_m"])
    side = plan["panel_n"]
    spacing = plan["panel_h_m"]
    offsets = (np.arange(side) + 0.5) * spacing
    uv = np.stack(np.meshgrid(offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 2)
    centers, normals = [], []
    for axis in range(3):
        tangential = [index for index in range(3) if index != axis]
        for orientation, face in ((-1, lower), (1, upper)):
            points = np.zeros((len(uv), 3))
            points[:, axis] = face[axis]
            points[:, tangential] = lower[tangential] + uv
            outward = np.zeros_like(points)
            outward[:, axis] = orientation
            centers.append(points)
            normals.append(outward)
    return np.concatenate(centers), np.concatenate(normals), spacing**2


def input_overrides(plan):
    vector = lambda x: " ".join(f"{value:.17g}" for value in x)
    return {
        "max_step": str(plan["steps"]),
        "amr.n_cell": " ".join(map(str, plan["grid"])),
        "amr.max_grid_size": str(plan["grid"][2]),
        "geometry.prob_lo": vector(plan["domain_m"][0]),
        **{f"p0.{axis}_probe": f"{value:.17g}" for axis, value in zip("xyz", plan["point072_m"])},
    }


def write_base_input(path, plan):
    """Write the original byte stream except for the crop, point and stop clock."""
    source = read_base_input()
    generated = source
    original_lines = []
    for key, value in input_overrides(plan).items():
        prefix = key.encode("ascii") + b" = "
        pattern = re.compile(rb"(?m)^" + re.escape(prefix) + rb"[^\n]+$")
        matches = pattern.findall(generated)
        if len(matches) != 1:
            raise ValueError(f"Original input does not uniquely contain {key}")
        updated = prefix + value.encode("ascii")
        original_lines.append((updated, matches[0]))
        generated = pattern.sub(updated, generated, count=1)
    restored = generated
    for updated, original in original_lines:
        restored = restored.replace(updated + b"\n", original + b"\n", 1)
    if restored != source:
        raise ValueError("Compact input changed physics fields outside its registered overrides")
    Path(path).write_bytes(generated)
    return sha256(generated).hexdigest()
