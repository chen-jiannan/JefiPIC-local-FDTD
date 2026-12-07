"""Map finalized FP64 surface rows directly to the original compact TF4 ring."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from online_history import CompactSurfaceHistory


THREADS = 128
SUMMARY = 21
FLUX_TOL = 5e-14


class SurfaceAuditFailure(ValueError):
    """The device publication failed a per-frame physics audit."""


CUDA = r'''
extern "C" __global__ void map_surface(
        const double* frame, const int* offsets, const int* rows, const double* weights,
        const double* area, const double* axial_area, const double* normals,
        const int nface, const int nshell, double* result, double* terms, double* checks) {
    const int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= nshell) return;
    double rho = 0.0, jx = 0.0, jy = 0.0, jz = 0.0;
    // Preserve the original mapper's ascending face and row order at edges and corners.
    for (int slot = offsets[col]; slot < offsets[col + 1]; ++slot) {
        const int r = rows[slot];
        const double sigma = frame[4*r];
        const double x = frame[4*r+1], y = frame[4*r+2], z = frame[4*r+3];
        const double nx = normals[3*r], ny = normals[3*r+1], nz = normals[3*r+2];
        const double normal = (x*nx + y*ny) + z*nz;
        const double tx = x - normal*nx, ty = y - normal*ny, tz = z - normal*nz;
        const double a = area[r], w = weights[r];
        rho += sigma*w;
        jx += tx*w;
        jy += ty*w;
        jz += tz*w;
        terms[r] = sigma*a;
        terms[nface+r] = fabs(sigma)*a;
        terms[2*nface+r] = sigma*axial_area[r];
        terms[3*nface+r] = z*a;
        terms[4*nface+r] = a*tx;
        terms[5*nface+r] = a*ty;
        terms[6*nface+r] = a*tz;
        terms[7*nface+r] = a*sqrt((tx*tx + ty*ty) + tz*tz);
        checks[r] = fabs(normal);
        checks[nface+r] = sqrt((x*x + y*y) + z*z);
        checks[2*nface+r] = !(isfinite(sigma) && isfinite(x) && isfinite(y) && isfinite(z));
    }
    result[col] = rho;
    result[nshell+col] = jx;
    result[2*nshell+col] = jy;
    result[3*nshell+col] = jz;
}

extern "C" __global__ void write_tf4(
        const double* current, const double* previous, const int start_tick, const int overwrite,
        const int capacity, const int width, double* rho, double* jx, double* jy, double* jz) {
    const int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= width) return;
    double* arrays[4] = {rho, jx, jy, jz};
    for (int component = 0; component < 4; ++component) {
        const int i = component*width+col;
        const double value = current[i];
        double* history = arrays[component];
        for (int row = 0; row < overwrite; ++row) {
            const double a = (row + 1) * 0.25;
            history[((start_tick+row)%capacity)*width+col] = (1.0-a)*previous[i]+a*value;
        }
        for (int row = overwrite; row < overwrite+4; ++row) {
            history[((start_tick+row)%capacity)*width+col] = value;
        }
    }
}
'''


def mapping_plan(mapper, shell, axial_area):
    """Build the actual frozen mapper's six face slices and grouped source IDs."""
    volume = float(mapper.volume)
    shape = (mapper.nx, mapper.ny, mapper.nz)
    ids = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    faces = [ids[0, :, :], ids[-1, :, :], ids[:, 0, :], ids[:, -1, :], ids[:, :, 0], ids[:, :, -1]]
    offsets = np.r_[0, np.cumsum([face.size for face in faces])]
    if (not np.array_equal(mapper.offsets, offsets)
            or not np.array_equal(mapper.shapes, [face.shape for face in faces])):
        raise ValueError('Surface row layout differs from the frozen mapper faces')
    targets = np.concatenate([face.ravel() for face in faces])
    if not np.array_equal(np.unique(targets), shell):
        raise ValueError('Mapped surface support differs from the compact TF4 source indices')
    order = np.argsort(targets, kind='stable').astype(np.int32)
    counts = np.bincount(np.searchsorted(shell, targets), minlength=len(shell))
    if not np.all((counts >= 1) & (counts <= 3)):
        raise ValueError('Bad surface face, edge or corner contributions')
    n = len(targets)
    if (volume <= 0. or not np.isfinite(volume) or mapper.aw.shape != (n,) or mapper.normals.shape != (n, 3)
            or axial_area.shape != (n,) or np.any(mapper.aw <= 0.)
            or not all(np.isfinite(v).all() for v in (mapper.aw, mapper.normals, axial_area))):
        raise ValueError('Invalid mapper weights or normals')
    return (np.r_[0, np.cumsum(counts)].astype(np.int32), order, mapper.aw / volume,
            np.ascontiguousarray(mapper.aw), np.ascontiguousarray(axial_area), np.ascontiguousarray(mapper.normals))


def summary_metrics(values, volume):
    """Apply the original transfer gate and record the original mapper diagnostics."""
    if not np.isfinite(values).all() or values[10] != 0.:
        raise SurfaceAuditFailure('Nonfinite finalized surface or mapped source')
    sigma, abs_sigma, dipole, kz = values[:4]
    scattered, incident, volume_flux, absolute, legacy_q, legacy_dipole = values[15:]
    error = abs(sigma - incident - scattered)
    limit = FLUX_TOL * (absolute + abs_sigma)
    if error > limit:
        raise SurfaceAuditFailure('Original closed Yee flux transfer failed before TF4 publication')
    mapper = np.array([
        abs(values[11] * volume - sigma) / max(abs_sigma, 1e-300),
        np.linalg.norm(values[12:15] * volume - values[4:7]) / max(values[7], 1e-300),
        values[8] / max(values[9], 1e-300),
    ])
    if not np.isfinite(mapper).all():
        raise SurfaceAuditFailure('Nonfinite mapper audit')
    return (np.array([legacy_q, sigma, incident, scattered, volume_flux, absolute]),
            np.array([legacy_dipole, dipole]), float(kz), mapper, float(error / max(limit, 1e-300)))


def event(cp):
    recorded = cp.cuda.Event()
    recorded.record()
    return recorded


class DeviceSurfaceHistory(CompactSurfaceHistory):
    def __init__(self, cp, spec, dt, factor, history_coarse, mapper, axial_area):
        super().__init__(cp, spec, dt, factor, history_coarse)
        starting = perf_counter()
        plan = mapping_plan(mapper, self.source_indices_host, axial_area)
        self.plan_sha256 = sha256(b''.join(np.ascontiguousarray(a).tobytes() for a in plan)).hexdigest()
        self.plan = tuple(cp.asarray(a) for a in plan)
        self.volume = mapper.volume
        self.nface = len(mapper.aw)
        self.width = len(self.source_indices_host)
        self.grid = ((self.width + THREADS - 1) // THREADS,)
        self.current = cp.empty((4, self.width), dtype=cp.float64)
        self.previous = cp.zeros_like(self.current)
        self.terms = cp.empty((8, self.nface), dtype=cp.float64)
        self.checks = cp.empty((3, self.nface), dtype=cp.float64)
        self.summary = cp.empty(SUMMARY, dtype=cp.float64)
        self.pin = cp.cuda.alloc_pinned_memory(self.summary.nbytes)
        self.host_summary = np.frombuffer(self.pin, dtype=np.float64, count=SUMMARY)
        self.plan_wall_s = perf_counter() - starting
        started = perf_counter()
        options = ('--std=c++11', '--fmad=false')
        self.map_kernel = cp.RawKernel(CUDA, 'map_surface', options=options)
        self.write_kernel = cp.RawKernel(CUDA, 'write_tf4', options=options)
        self.map_kernel.compile()
        self.write_kernel.compile()
        self.compile_wall_s = perf_counter() - started

    def publish(self, frame):
        cp = self.cp
        if frame.shape != (4 * self.nface + 6,) or frame.dtype != np.float64 or not frame.flags.c_contiguous:
            raise ValueError('Unexpected packed surface frame for compact publication')
        self.map_kernel(self.grid, (THREADS,), (frame, *self.plan, np.int32(self.nface), np.int32(self.width),
                                               self.current, self.terms, self.checks))
        cp.sum(self.terms, axis=1, out=self.summary[:8])
        cp.max(self.checks, axis=1, out=self.summary[8:11])
        cp.sum(self.current, axis=1, out=self.summary[11:15])
        self.summary[15:] = frame[4*self.nface:]
        copy_start = event(cp)
        self.summary.get(stream=cp.cuda.Stream.null, out=self.host_summary, blocking=False)
        done = event(cp)
        done.synchronize()
        result = summary_metrics(self.host_summary, self.volume)
        started = perf_counter()
        overwrite = self.factor if self._advances else 0
        self.write_kernel(self.grid, (THREADS,), (self.current, self.previous, np.int32(self.fine_tick-overwrite),
                                                 np.int32(overwrite), np.int32(self.history_len),
                                                 np.int32(self.width), *self.history))
        self.previous, self.current = self.current, self.previous
        self.fine_tick += self.factor
        self._advances += 1
        self._publication_wall_s += perf_counter() - started
        return result, (copy_start, done)

    def report(self):
        return {**super().report(), 'device_mapper': True, 'mapper_plan_sha256': self.plan_sha256,
                'mapped_rows': self.nface, 'summary_scalars_per_publication': SUMMARY,
                'all_published_rows_verified_zero_interior': True,
                'interior_zero_proof': 'Every mapped source target matches the sealed shell. No interior target is written.',
                'full_sigmaK_D2H_bytes': 0, 'TF4_history_H2D_bytes': 0,
                'scalar_D2H_bytes': self.summary.nbytes * self._advances,
                'history_publication_timing_includes': 'TF4 GPU write enqueue and original ring clock update',
                'setup_plan_wall_s': self.plan_wall_s, 'kernel_compile_or_cache_load_wall_s': self.compile_wall_s}
