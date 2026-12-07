"""Find previously collected native D625 WarpX surface diagnostics."""

from hashlib import sha256
from pathlib import Path
import re

from case import BASE_INPUT_SHA256, read_base_input


_FACES = ("xlo", "xhi", "ylo", "yhi", "zlo", "zhi")
_CAPTURE_NAMES = tuple(f"{prefix}_{face}" for prefix in ("fi", "fk_h") for face in _FACES)
_ARCHIVE_FOLDERS = (
    ("p55ev_d625_pair", "report_*/WARPX"),
    ("p55es_distance_curve", "report_*/D625_WARPX"),
)
_PILOT = Path("V036_P54_25K_ONLINE_PILOT")
_NATIVE_FILES = ("inputs", "warpx_used_inputs", "run.log")
_DIAGNOSTIC_FILES = ("p0", "number", "momentum", "fi_e_bounds", "fi_i_bounds")
_DIAG_LIST = re.compile(rb"(?m)^warpx\.reduced_diags_names[ \t]*=[ \t]*([^\r\n#]+)")
_FULL_DIAGNOSTICS = re.compile(rb"(?m)^(?:diagnostics\.diags_names|[^\s.=]+\.diag_type|"
                               rb"amr\.check_int|amr\.plot_int)[ \t]*=")
_PLANE_DIAGNOSTICS = re.compile(rb"(?m)^([^\s.=]+)\.probe_geometry[ \t]*=[ \t]*Plane\b")


def _known_candidates(root):
    paths = []
    for arm, pattern in _ARCHIVE_FOLDERS:
        archive = root / _PILOT / arm
        paths.extend(sorted((item for item in archive.glob(pattern) if item.is_dir()), reverse=True))
    return list(dict.fromkeys(item.resolve() for item in paths))


def _diagnostics(content):
    reduced = _DIAG_LIST.findall(content)
    return {
        "input_reduced_diagnostics": reduced[0].decode("ascii", errors="replace").split()
        if len(reduced) == 1 else None,
        "input_plane_diagnostic_names": [name.decode("ascii", errors="replace")
                                         for name in _PLANE_DIAGNOSTICS.findall(content)],
        "input_declares_plot_checkpoint_or_full_diagnostic": bool(_FULL_DIAGNOSTICS.search(content)),
    }


def _inventory(folder, capture_names):
    """Use filenames to screen candidates before validating potentially large traces."""
    reduced = folder / "reduced"
    listed = sorted(path.name for path in reduced.glob("*.txt") if path.is_file())
    required = [*map(Path, _NATIVE_FILES), *(
        Path("reduced") / f"{name}.txt" for name in (*_DIAGNOSTIC_FILES, *capture_names)
    )]
    missing = [path.as_posix() for path in required if not (folder / path).is_file()]
    record = {"path": str(folder), "exists": folder.is_dir(), "reduced_files": listed,
              "missing_native_or_diagnostic_files": missing}
    record["plotfile_headers"] = sorted({path.relative_to(folder).as_posix()
                                        for pattern in ("plt*/Header", "diags/*/Header", "diagnostics/*/Header")
                                        for path in folder.glob(pattern) if path.is_file()})
    input_path = folder / "inputs"
    if input_path.is_file():
        content = input_path.read_bytes()
        fingerprint = sha256(content).hexdigest()
        record.update(
            input_sha256=fingerprint,
            original_frozen_D625_input=fingerprint == BASE_INPUT_SHA256,
            **_diagnostics(content),
        )
    return record


def find_native_archive(server_root, validate, explicit=None, *, capture_names=_CAPTURE_NAMES):
    """Return a reusable directory and an audit of archive selection.

    ``validate`` owns the case, native log, time and waveform checks. It must
    raise on a mismatch. The inventory records an audit and flags complete
    arrays that failed validation so the caller cannot silently replace them.
    An explicit directory always requires validation before any solver launch.
    """
    root = Path(server_root).resolve()
    explicit_choice = explicit is not None
    paths = [Path(explicit).resolve()] if explicit_choice else _known_candidates(root)
    records = []
    original = _diagnostics(read_base_input())
    conflicts = False
    for candidate in paths:
        try:
            record = _inventory(candidate, capture_names)
        except OSError as error:
            records.append({"path": str(candidate), "status": "ARCHIVE_READ_FAILED", "error": str(error)})
            conflicts = True
            continue
        records.append(record)
        if record["missing_native_or_diagnostic_files"]:
            listed = set(record["reduced_files"])
            complete_faces = all(f"{name}.txt" in listed for name in capture_names)
            alternate_planes = [name for name in record.get("input_plane_diagnostic_names", ())
                                if f"{name}.txt" in listed]
            possible_full_surface_data = (complete_faces or len(alternate_planes) >= 6
                                          or bool(record["plotfile_headers"]))
            conflicts = conflicts or possible_full_surface_data
            if possible_full_surface_data:
                record["status"] = "POTENTIAL_SURFACE_ARCHIVE_REQUIRES_REVIEW"
            elif record.get("original_frozen_D625_input"):
                record["status"] = "ORIGINAL_D625_DIRECT_DIAGNOSTICS_ONLY"
            else:
                record["status"] = "INCOMPLETE_NATIVE_ARCHIVE"
            continue
        try:
            validate(candidate)
        except Exception as error:
            record.update(status="NATIVE_ARCHIVE_VALIDATION_FAILED", error=f"{type(error).__name__}: {error}")
            conflicts = True
            continue
        record["status"] = "VERIFIED_REUSABLE"
        return candidate, dict(status="VERIFIED_REUSABLE", safe_for_new_run=False, selected=str(candidate),
                               explicit=explicit_choice, frozen_original_D625_diagnostics=original,
                               candidates=records)

    blocked = explicit_choice or conflicts
    return None, {
        "status": "ARCHIVE_REVIEW_REQUIRED" if blocked else "NO_REUSABLE_SURFACE_ARCHIVE_FOUND",
        "safe_for_new_run": not blocked,
        "selected": None,
        "explicit": explicit_choice,
        "frozen_original_D625_diagnostics": original,
        "searched_patterns": [str(root / _PILOT / arm / pattern) for arm, pattern in _ARCHIVE_FOLDERS],
        "candidates": records,
    }
