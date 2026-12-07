"""Launch the sealed WarpX binary and record native process telemetry."""

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
from time import monotonic, time_ns

from gpu_activity import GPUActivity


PILOT = Path("V036_P54_25K_ONLINE_PILOT")
CA_BUILD = PILOT / "p55ca_fair_h100/WARPX_CUDA_BUILD.json"
CA_BINARY = (PILOT / "p55bo_far_efficiency/warpx_cuda_26.11_14bbd9dffe1a"
             / "bin/warpx.3d.NOMPI.CUDA.DP.PDP.EB")
POLL_S = 2.0


class ResourceError(RuntimeError):
    """The requested environment could not run the registered GPU case."""


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(2**20), b""):
            checksum.update(part)
    return checksum.hexdigest()


def save_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def find_binary(root, expected_sha):
    explicit = os.environ.get("WARPX_EXE")
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        candidates = []
        receipt = root / CA_BUILD
        if receipt.is_file():
            registered = json.loads(receipt.read_text(encoding="utf-8"))
            if registered.get("executable_sha256") == expected_sha:
                candidates.append(Path(registered["executable"]))
        candidates.extend([root / CA_BINARY])
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            with path.open("rb") as stream:
                is_linux_binary = stream.read(4) == b"\x7fELF"
            if is_linux_binary and sha256(path) == expected_sha:
                return path.resolve()
    raise ResourceError(
        "The sealed D625 CUDA WarpX executable was not found. "
        "Set WARPX_EXE to the Linux executable previously used for P55EV."
    )


def smi(gpu, query):
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", gpu, query, "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT, timeout=8,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ResourceError(f"GPU telemetry query failed: {error}") from error
    return [[field.strip() for field in row] for row in csv.reader(raw.splitlines()) if row]


def gpu_info(selector):
    cols = ("index", "uuid", "name", "memory.free", "memory.total", "driver_version", "pci.bus_id")
    rows = smi(selector, "--query-gpu=" + ",".join(cols))
    if len(rows) != 1 or len(rows[0]) != len(cols):
        raise ResourceError("GPU_ID must select exactly one physical GPU")
    gpu = dict(zip(cols, rows[0]))
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", gpu["uuid"]):
        raise ResourceError("No physical GPU UUID could be resolved")
    if "H100" not in gpu["name"]:
        raise ResourceError("Use an H100 for the original SM90 build and the D625 comparison")
    gpu["free_GiB"] = float(gpu["memory.free"]) / 1024.0
    return gpu


def process_memory(uuid):
    rows = smi(uuid, "--query-compute-apps=pid,used_gpu_memory")
    return {int(pid): int(mib) for pid, mib in (r for r in rows if len(r) == 2)
            if pid.isdigit() and mib.isdigit()}


def available_ram_gib():
    text = Path("/proc/meminfo").read_text(encoding="ascii")
    value = re.search(r"^MemAvailable:\s+(\d+)\s+kB", text, re.M)
    if not value:
        raise ResourceError("Linux MemAvailable is unavailable")
    return int(value[1]) / 2**20


def preflight(directory, disk_gib, gpu_gib, host_gib=6.0):
    gpu = gpu_info(os.environ.get("GPU_ID", "0"))
    cpu_set = sorted(os.sched_getaffinity(0))
    report = {
        "gpu": gpu,
        "available_host_GiB": available_ram_gib(),
        "available_disk_GiB": shutil.disk_usage(directory).free / 2**30,
        "min_gpu_GiB": gpu_gib,
        "min_disk_GiB": disk_gib,
        "min_host_GiB": host_gib,
        "cpu_cores": cpu_set[:8],
    }
    report["resources_pass"] = (
        gpu["free_GiB"] >= gpu_gib and report["available_disk_GiB"] >= disk_gib
        and report["available_host_GiB"] >= host_gib
    )
    return report


def _stop(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=12)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_native(binary, directory, pre):
    gpu = pre["gpu"]
    cores = pre["cpu_cores"]
    uuid = gpu["uuid"]
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE"):
        if os.environ.get(key, "1") != "1":
            raise ResourceError("Run as one standalone CUDA process without mpiexec")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OMP_NUM_THREADS=str(len(cores)), OMP_PROC_BIND="false")
    command = [str(binary), "inputs"]
    if shutil.which("taskset"):
        command = ["taskset", "-c", ",".join(map(str, cores)), *command]
    else:
        raise ResourceError("Linux taskset is required to bind the original worker CPU cores")
    activity = GPUActivity(uuid)
    active_samples, mem_samples, mem_errors = [], [], []
    cpu_peak_kib = 0
    path = directory / "run.log"
    activity.begin()
    try:
        with path.open("x", encoding="utf-8") as log:
            start_us, start = time_ns() // 1000, monotonic()
            process = subprocess.Popen(command, cwd=directory, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            print(f"P55FI WarpX PID {process.pid} GPU {uuid}, log {path}", flush=True)
            progress = start
            try:
                while True:
                    try:
                        process.wait(timeout=POLL_S)
                        wall = monotonic() - start
                        stop_us = time_ns() // 1000
                        active_samples.extend(activity.poll())
                        break
                    except subprocess.TimeoutExpired:
                        active_samples.extend(activity.poll())
                        try:
                            memory = process_memory(uuid).get(process.pid)
                            if memory is not None:
                                mem_samples.append([round(monotonic() - start, 3), memory])
                        except ResourceError as error:
                            mem_errors.append(str(error))
                        try:
                            status = Path(f"/proc/{process.pid}/status").read_text(encoding="ascii")
                            peak = re.search(r"^VmHWM:\s+(\d+)\s+kB", status, re.M)
                            if peak:
                                cpu_peak_kib = max(cpu_peak_kib, int(peak[1]))
                        except OSError:
                            pass
                        if monotonic() - progress >= 30:
                            progress = monotonic()
                            print(f"P55FI native elapsed {progress - start:.1f} s", flush=True)
            finally:
                _stop(process)
    finally:
        telemetry = activity.report()
        activity.close()
    positive = [row for row in active_samples
                if start_us <= row["timestamp_us"] <= stop_us
                and (row["sm_percent"] or row["memory_percent"])]
    own_activity = any(row["pid"] == process.pid for row in positive)
    foreign = [row for row in positive if row["pid"] != process.pid]
    clean = (own_activity and not foreign and telemetry["coverage_complete"]
             and telemetry["max_poll_interval_s"] <= 4 * POLL_S)
    report = {
        "wall_s": wall,
        "pid": process.pid,
        "exit_code": process.returncode,
        "gpu": gpu,
        "cpu_cores": cores,
        "memory_poll_interval_nominal_s": POLL_S,
        "sampled_process_GPU_peak_GiB": max((row[1] for row in mem_samples), default=0) / 1024
        if mem_samples else None,
        "sampled_process_CPU_RSS_peak_GiB": cpu_peak_kib / 2**20 if cpu_peak_kib else None,
        "process_GPU_MiB_samples": mem_samples,
        "memory_poll_errors": mem_errors,
        "NVML_activity_coverage": telemetry,
        "own_activity_observed": own_activity,
        "foreign_active_samples": foreign,
        "timing_GPU_clean": clean,
    }
    save_json(directory / "NATIVE_RUNTIME.json", report)
    if process.returncode:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 12000))
            tail = stream.read().decode("utf-8", errors="replace")
        print(tail, flush=True)
        if any(term in tail.lower() for term in ("out of memory", "cudaerrormemoryallocation")):
            raise ResourceError(f"WarpX GPU memory allocation failed. Read {path}")
        raise RuntimeError(f"WarpX native process exited {process.returncode}. Read {path}")
    return report


def native_log_summary(path, grid, spacing, dt, steps, runtime):
    import numpy as np

    log = path.read_text(encoding="utf-8", errors="replace")
    res = re.search(r"^Level 0: dt = ([^\s;]+)\s*; dx = ([^\s;]+)\s*; dy = ([^\s;]+)\s*; dz = ([^\s;]+)",
                    log, re.M)
    domain = re.search(r"^\s*Level\s+0\s+(\d+)\s+grids?\s+(\d+)\s+cells\s+(\S+)\s+% of domain", log, re.M)
    step_ids = [int(value) for value in re.findall(r"^STEP (\d+) ends\.", log, re.M)]
    if (not res or not domain or int(domain[2]) != int(np.prod(grid)) or float(domain[3]) != 100.0
            or step_ids != list(range(1, steps + 1)) or "finalized" not in log):
        raise ValueError("Native log did not certify the selected grid, clock and full progression")
    np.testing.assert_allclose(np.asarray(res.groups(), dtype=float), [dt, spacing, spacing, spacing],
                               rtol=1e-8, atol=0.0)
    for pattern in (r"^Precision:\s*\|\s*DOUBLE\b", r"^Particle precision:\s*\|\s*DOUBLE\b",
                    r"^Maxwell Solver:\s*\|\s*ECT\b"):
        if re.search(pattern, log, re.M) is None:
            raise ValueError(f"Native log did not confirm {pattern}")
    devices = re.findall(r"^CUDA initialized with\s+(\d+)\s+(?:device|GPU)s?\b", log, re.M)
    if (devices and devices != ["1"]) or not (
        devices or runtime["own_activity_observed"] or runtime["process_GPU_MiB_samples"]
    ):
        raise ValueError("Native run did not provide single-GPU CUDA evidence")
    peaks = re.findall(r"^\[\s*The\s+Arena\]\s+max space used\s+\(MB\):\s*(\d+)", log, re.M)
    allocated = re.findall(r"^\[\s*The\s+Arena\]\s+max space allocated\s+\(MB\):\s*(\d+)", log, re.M)
    evolve = re.findall(r"^Evolve time =\s*([0-9.eE+\-]+)\s+s;", log, re.M)
    return {
        "steps_completed": steps,
        "grid": list(grid),
        "level0_boxes": int(domain[1]),
        "mesh_spacing_m": spacing,
        "dt_s": dt,
        "native_evolve_wall_s": float(evolve[-1]) if evolve else None,
        "main_arena_in_use_peak_GiB": int(peaks[-1]) / 1024 if peaks else None,
        "main_arena_allocated_peak_GiB": int(allocated[-1]) / 1024 if allocated else None,
    }
