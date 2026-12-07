"""Measure an independent worker process on the selected physical GPU."""

import importlib.util
import os
import signal
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter, time_ns


def _g4_monitor(eh, uuid):
    path = eh.PARENTS['BW'] / 'gpu_activity.py'
    spec = importlib.util.spec_from_file_location('p55ev_pinned_gpu_activity', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GPUActivity(uuid)


def _observe(ep, monitor, uuid, child, stop, samples, memory, memory_errors, activity_errors):
    while not stop.is_set():
        started = perf_counter()
        try:
            samples.extend(monitor.poll())
        except Exception as exc:
            activity_errors.append(repr(exc))
            return
        try:
            value = ep.process_vram(uuid, child.pid)
            if value is not None:
                memory.append(value)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            memory_errors.append(str(exc))
        stop.wait(max(0., 1. - (perf_counter() - started)))


def _stop_worker(child):
    if child.poll() is not None:
        return

    # The Python WarpX wrapper handles termination and cleans up its native child.
    try:
        if os.name == 'posix':
            os.killpg(child.pid, signal.SIGTERM)
        else:
            child.terminate()
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=20.)
    except subprocess.TimeoutExpired:
        try:
            if os.name == 'posix':
                os.killpg(child.pid, signal.SIGKILL)
            else:
                child.kill()
        except ProcessLookupError:
            pass
        child.wait()


def launch(entry, ep, eh, out, arm, gpu, cores):
    """Record the direct wrapper wall; native WarpX telemetry remains separate."""
    if arm not in ('--g4-worker', '--warpx-worker'):
        raise ValueError(f'Unexpected worker arm: {arm}')
    uuid = gpu['uuid']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               NUMBA_CUDA_PER_THREAD_DEFAULT_STREAM='0', CUDA_PYTHON_CUDA_PER_THREAD_DEFAULT_STREAM='0',
               OMP_NUM_THREADS=str(len(cores)), NUMBA_NUM_THREADS=str(len(cores)),
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_PROC_BIND='false')
    command = [sys.executable, '-B', '-u', str(entry), arm, str(out)]
    monitor = _g4_monitor(eh, uuid) if arm == '--g4-worker' else None
    log = out / 'WORKER.log'
    stop = Event()
    samples, memory, memory_errors, activity_errors = [], [], [], []
    sampler = None
    try:
        if monitor is not None:
            from ef_activity import sampled_activity

            monitor.begin()
        with log.open('x', encoding='utf-8') as stream:
            start_us, start = time_ns() // 1000, perf_counter()
            child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=(os.name == 'posix'))
            try:
                if monitor is not None:
                    sampler = Thread(target=_observe, args=(ep, monitor, uuid, child, stop, samples, memory,
                                                           memory_errors, activity_errors), daemon=True)
                    sampler.start()
                print(f'P55EV START {arm} {uuid} PID {child.pid}\nWorker log: {log}', flush=True)
                while True:
                    try:
                        child.wait(timeout=30.)
                        break
                    except subprocess.TimeoutExpired:
                        print(f'P55EV {arm} elapsed {perf_counter() - start:.1f} s', flush=True)
            finally:
                _stop_worker(child)
                finish, stop_us = perf_counter(), time_ns() // 1000
                stop.set()
                if sampler is not None and sampler.ident is not None:
                    sampler.join()
                runtime = dict(process_wall_s=finish-start, pid=child.pid, returncode=child.returncode,
                               start_us=start_us, stop_us=stop_us, GPU=gpu, CPU_cores=list(cores),
                               timing_scope='Python worker process launch through observed exit')
                if monitor is not None:
                    try:
                        samples.extend(monitor.poll())
                    except Exception as exc:
                        activity_errors.append(repr(exc))
                    telemetry = monitor.report()
                    if activity_errors:
                        telemetry['coverage_complete'] = False
                    activity = sampled_activity(telemetry, samples, child.pid, [(start_us, stop_us)])
                    runtime.update(peak_sampled_GPU_GiB=max(memory, default=None), activity=activity,
                                   clean=activity['status'] == 'NO_FOREIGN_GPU_ACTIVITY_SAMPLED',
                                   NVML=telemetry, NVML_samples=samples, activity_errors=activity_errors,
                                   memory_sample_count=len(memory), memory_query_error_count=len(memory_errors),
                                   memory_first_query_error=next(iter(memory_errors), None))
                ep.dump(out / 'PROCESS_RUNTIME.json', runtime)
    finally:
        if monitor is not None:
            monitor.close()
    if runtime['returncode']:
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 8000))
            print(stream.read().decode('utf-8', errors='replace'), flush=True)
    return runtime
