#!/usr/bin/env python3
"""Recompute relative L2 errors from the bundled processed waveforms."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"
COMPONENTS = ("Ex", "Ey", "Ez", "Bx", "By", "Bz")
QUANTITIES = {"E": COMPONENTS[:3], "B": COMPONENTS[3:]}
QUANTITIES.update({name: (name,) for name in COMPONENTS})
COORDINATES = ("time", "x", "y", "z")


def columns(case):
    return tuple(case.get("coordinates", COORDINATES)) + tuple(
        f"{series}_{component}"
        for series in case["series"]
        for component in case.get("components", COMPONENTS)
    )


def load_rows(case):
    path = verified_file(case, ".csv.gz")
    name = path.name
    fields = columns(case)
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"Unexpected CSV columns: {name}")
        rows = []
        for raw in reader:
            if None in raw or any(raw[key] is None for key in fields):
                raise ValueError(f"Incomplete row in {name}")
            row = tuple(float(raw[key]) for key in fields)
            if not all(math.isfinite(value) for value in row):
                raise ValueError(f"Nonfinite row in {name}")
            rows.append(row)
    validate_alignment(rows, case)
    return fields, rows


def verified_file(case, suffix):
    name = case["file"]
    if len(Path(name).parts) != 1 or not name.endswith(suffix):
        raise ValueError(f"Invalid data file name: {name}")
    path = DATA / name
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_hash != case["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return path


def validate_alignment(rows, case):
    frames, probes = case["frames"], case["probes"]
    if not (frames > 0 and probes > 0 and len(rows) == frames * probes):
        raise ValueError(f"Unexpected frame or probe count: {case['id']}")
    num_axes = len(case.get("coordinates", COORDINATES))
    coordinates = [row[1:num_axes] for row in rows[:probes]]
    if len(set(coordinates)) != probes:
        raise ValueError(f"Duplicate probe coordinates: {case['id']}")
    times = []
    for i in range(0, len(rows), probes):
        batch = rows[i:i + probes]
        time = batch[0][0]
        if any(row[0] != time for row in batch) or [row[1:num_axes] for row in batch] != coordinates:
            raise ValueError(f"Inconsistent frame layout: {case['id']}")
        times.append(time)
    if any(later <= earlier for earlier, later in zip(times, times[1:])):
        raise ValueError(f"Times must increase strictly: {case['id']}")
    if [times[0], times[-1]] != case["time_bounds"]:
        raise ValueError(f"Unexpected time bounds: {case['id']}")


def relative_l2(rows, indices, candidate, reference, quantity):
    group = QUANTITIES.get(quantity, (quantity,))
    left = [indices[f"{candidate}_{component}"] for component in group]
    right = [indices[f"{reference}_{component}"] for component in group]
    squared_error = math.fsum((row[i] - row[j]) ** 2 for row in rows for i, j in zip(left, right))
    reference_sq = math.fsum(row[j] ** 2 for row in rows for j in right)
    if reference_sq == 0.0:
        raise ValueError(f"Cannot normalize zero {reference} {quantity} norm")
    return math.sqrt(squared_error / reference_sq)


def verify():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format_version"] != 1:
        raise ValueError("Unsupported verification manifest format")
    report = []
    for case in manifest["cases"]:
        fields, rows = load_rows(case)
        indices = {name: index for index, name in enumerate(fields)}
        comparisons = []
        for comparison in case["comparisons"]:
            candidate, reference = comparison["candidate"], comparison["reference"]
            measured = {}
            for name, expected in comparison["relative_l2"].items():
                value = relative_l2(rows, indices, candidate, reference, name)
                if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=2e-14):
                    raise ValueError(
                        f"Metric mismatch for {case['id']} {candidate}/{reference} {name}. "
                        f"Expected {expected:.16g}, calculated {value:.16g}."
                    )
                measured[name] = value
            comparisons.append({"candidate": candidate, "reference": reference, "relative_l2": measured})
        item = {"case": case["id"], "frames": case["frames"], "comparisons": comparisons}
        if len(case.get("coordinates", COORDINATES)) > 1:
            item["probes"] = case["probes"]
        report.append(item)
    summaries = []
    for table in manifest.get("summaries", []):
        path = verified_file(table, ".csv")
        with path.open(encoding="ascii", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        if list(reader.fieldnames or ()) != table["columns"] or len(rows) != table["rows"]:
            raise ValueError(f"Unexpected summary layout: {path.name}")
        if not all(math.isfinite(float(value)) for row in rows for value in row.values()):
            raise ValueError(f"Nonfinite summary: {path.name}")
        summaries.append({"table": table["id"], "rows": len(rows), "sha256": table["sha256"]})
    return {"waveform_comparisons": report, "recorded_summaries": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print ratios as JSON")
    args = parser.parse_args()
    try:
        report = verify()
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        for case in report["waveform_comparisons"]:
            dimensions = f"{case['frames']} frames"
            if "probes" in case:
                dimensions += f", {case['probes']} probes"
            print(f"{case['case']} ({dimensions})")
            for item in case["comparisons"]:
                metrics = ", ".join(f"{name}={value * 100:.8g}%" for name, value in item["relative_l2"].items())
                print(f"  {item['candidate']} vs {item['reference']}: {metrics}")
        for table in report["recorded_summaries"]:
            print(f"{table['table']} ({table['rows']} rows; archived diagnostic table)")
        print("Data hashes and archived relative L2 metrics verified.")


if __name__ == "__main__":
    main()
