"""Read recent per-process GPU utilization from NVIDIA NVML without a CUDA context."""

import ctypes
import time


_NVML_SUCCESS = 0
_NVML_NOT_SUPPORTED = 3
_NVML_NO_PERMISSION = 4
_NVML_NOT_FOUND = 6
_NVML_INSUFFICIENT_SIZE = 7
_MAX_SAMPLES = 65536


class _Sample(ctypes.Structure):
    _fields_ = [
        ('pid', ctypes.c_uint), ('timestamp_us', ctypes.c_ulonglong),
        ('sm_percent', ctypes.c_uint), ('memory_percent', ctypes.c_uint),
        ('encoder_percent', ctypes.c_uint), ('decoder_percent', ctypes.c_uint),
    ]


class GPUActivity:
    """Report sampled kernel/memory activity independently of allocated VRAM.

    NVML returns process samples newer than the supplied CPU timestamp
    cursor. Missing telemetry is reported separately from a successful poll
    with no samples. The caller should confirm it observed its own worker and
    check the sampling cadence before considering a run clean.
    """

    def __init__(self, uuid):
        self.uuid = uuid
        self._lib = None
        self._initialized = False
        self._device = ctypes.c_void_p()
        self._disabled = False
        self._cursor = None
        self._last_mono = None
        self.start_us = self.last_poll_us = None
        self.polls = self.successful_polls = self.sample_count = 0
        self.errors = 0
        self.first_error = self.last_error = None
        self.max_poll_interval_s = 0.

    def _record_error(self, message):
        self.errors += 1
        if self.first_error is None:
            self.first_error = message
        self.last_error = message

    def _describe(self, name, code):
        raw = self._lib.nvmlErrorString(code)
        description = raw.decode('utf-8', errors='replace') if raw else 'unavailable'
        return f'{name} returned {code}: {description}'

    def begin(self):
        if self.start_us is not None:
            raise RuntimeError('Create a new GPUActivity instance for each measured phase')
        try:
            self._lib = lib = ctypes.CDLL('libnvidia-ml.so.1')
            lib.nvmlErrorString.argtypes = [ctypes.c_int]
            lib.nvmlErrorString.restype = ctypes.c_char_p
            lib.nvmlInit_v2.argtypes = []
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlShutdown.argtypes = []
            lib.nvmlShutdown.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByUUID.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByUUID.restype = ctypes.c_int
            lib.nvmlDeviceGetProcessUtilization.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_Sample), ctypes.POINTER(ctypes.c_uint), ctypes.c_ulonglong,
            ]
            lib.nvmlDeviceGetProcessUtilization.restype = ctypes.c_int
            code = lib.nvmlInit_v2()
            if code != _NVML_SUCCESS:
                raise RuntimeError(self._describe('nvmlInit_v2', code))
            self._initialized = True
            code = lib.nvmlDeviceGetHandleByUUID(self.uuid.encode('ascii'), ctypes.byref(self._device))
            if code != _NVML_SUCCESS:
                raise RuntimeError(self._describe('nvmlDeviceGetHandleByUUID', code))
        except (OSError, AttributeError, RuntimeError, UnicodeError) as exc:
            self._disabled = True
            self._record_error(str(exc))
        self.start_us = self._cursor = time.time_ns() // 1000
        self._last_mono = time.monotonic()

    def _read(self, buffer, count):
        return self._lib.nvmlDeviceGetProcessUtilization(
            self._device, buffer, ctypes.byref(count), self._cursor,
        )

    def _failed_query(self, code):
        if code in (_NVML_NOT_SUPPORTED, _NVML_NO_PERMISSION):
            self._disabled = True
        self._record_error(self._describe('nvmlDeviceGetProcessUtilization', code))
        return []

    def poll(self):
        if self.start_us is None:
            raise RuntimeError('Call GPUActivity.begin() before polling')
        now, mono = time.time_ns() // 1000, time.monotonic()
        wall_elapsed = (now - (self.last_poll_us or self.start_us)) * 1e-6
        interval = mono - self._last_mono
        if wall_elapsed < 0 or abs(wall_elapsed - interval) > 5.:
            self._record_error('Host clock stepped during NVML process-utilization sampling')
        self.max_poll_interval_s = max(self.max_poll_interval_s, interval)
        self.last_poll_us, self._last_mono = now, mono
        self.polls += 1
        if self._disabled or not self._initialized:
            return []

        count = ctypes.c_uint()
        code = self._read(None, count)
        if code == _NVML_NOT_FOUND or (code == _NVML_SUCCESS and count.value == 0):
            self.successful_polls += 1
            return []
        if code not in (_NVML_SUCCESS, _NVML_INSUFFICIENT_SIZE):
            return self._failed_query(code)

        capacity = max(count.value, 1)
        for _ in range(4):
            if capacity > _MAX_SAMPLES:
                self._record_error('NVML process-utilization sample buffer exceeds supported bound')
                return []
            samples = (_Sample * capacity)()
            count = ctypes.c_uint(capacity)
            code = self._read(samples, count)
            if code == _NVML_INSUFFICIENT_SIZE:
                capacity = max(2 * capacity, count.value)
                continue
            if code == _NVML_NOT_FOUND:
                self.successful_polls += 1
                return []
            if code != _NVML_SUCCESS:
                return self._failed_query(code)
            if count.value > capacity:
                self._record_error('NVML reported more samples than the supplied buffer can hold')
                return []
            self.successful_polls += 1
            break
        else:
            self._record_error('NVML process-utilization buffer changed size repeatedly')
            return []

        rows = []
        seen = set()
        latest = self._cursor
        for sample in samples[:count.value]:
            if sample.timestamp_us <= self._cursor:
                continue
            if sample.timestamp_us > max(now, time.time_ns() // 1000) + 5_000_000:
                self._record_error('NVML process-utilization timestamp is ahead of host time')
                continue
            latest = max(latest, sample.timestamp_us)
            if sample.pid == 0 or max(sample.sm_percent, sample.memory_percent) > 100:
                self._record_error('NVML returned an invalid process ID or SM/memory utilization')
                continue
            identity = tuple(getattr(sample, field) for field, _ in _Sample._fields_)
            if identity in seen:
                continue
            seen.add(identity)
            row = dict(zip((field for field, _ in _Sample._fields_), identity))
            for field in ('encoder_percent', 'decoder_percent'):
                if row[field] > 100:
                    row[field] = None
            rows.append(row)
        self._cursor = latest
        self.sample_count += len(rows)
        return sorted(rows, key=lambda sample: (sample['timestamp_us'], sample['pid']))

    def report(self):
        return dict(
            source='NVML nvmlDeviceGetProcessUtilization',
            uuid=self.uuid,
            available=self.successful_polls > 0,
            coverage_complete=self.successful_polls > 0 and self.errors == 0,
            polls=self.polls,
            successful_polls=self.successful_polls,
            sample_count=self.sample_count,
            errors=self.errors,
            first_error=self.first_error,
            last_error=self.last_error,
            start_us=self.start_us,
            last_poll_us=self.last_poll_us,
            max_poll_interval_s=self.max_poll_interval_s,
        )

    def close(self):
        if self._initialized:
            self._lib.nvmlShutdown()
            self._initialized = False
