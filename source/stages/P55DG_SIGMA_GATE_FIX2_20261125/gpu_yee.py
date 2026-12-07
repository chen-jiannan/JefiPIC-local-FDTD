"""FP64 CUDA port of the frozen Local-FDTD Yee/CPML field-step operator."""

import numpy as np


CUDA_SOURCE = r"""
// Keep CPML auxiliary updates and masks in the same arithmetic order as CPU.
// CUDA's x thread index follows the contiguous z axis of the C-order arrays.
template <int Axis>
__device__ __forceinline__ int coord(int i, int j, int k) {
    return Axis == 0 ? i : Axis == 1 ? j : k;
}

template <int Axis, int Direction>
__device__ __forceinline__ double derivative(
    const double* field, int i, int j, int k, int ny, int nz, double h
) {
    // The input is staggered relative to the output on the derivative axis.
    const int input_ny = ny + (Axis == 1 ? Direction : 0);
    const int input_nz = nz + (Axis == 2 ? Direction : 0);
    const int center = (i * input_ny + j) * input_nz + k;
    const int stride = Axis == 0 ? input_ny * input_nz : Axis == 1 ? input_nz : 1;
    if (Direction < 0) {
        return (field[center] - field[center - stride]) / h;
    }
    return (field[center + stride] - field[center]) / h;
}

__device__ __forceinline__ double cpml_term(
    double deriv, double* psi, const double* b, const double* c,
    const double* kappa, int out_idx, int coeff_idx
) {
    const double next = b[coeff_idx] * psi[out_idx] + c[coeff_idx] * deriv;
    psi[out_idx] = next;
    return deriv / kappa[coeff_idx] + next;
}

template <int Axis1, int Axis2>
__device__ __forceinline__ void magnetic(
    double* out, const double* first, const double* second, double* psi1, double* psi2,
    const double* b1, const double* c1, const double* kap1,
    const double* b2, const double* c2, const double* kap2,
    const unsigned char* mask, int nx, int ny, int nz, double dt, double h
) {
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx || j >= ny || k >= nz) return;
    const int flat = (i * ny + j) * nz + k;
    const int u = coord<Axis1>(i, j, k);
    const int v = coord<Axis2>(i, j, k);
    const int end1 = coord<Axis1>(nx, ny, nz) - 1;
    const int end2 = coord<Axis2>(nx, ny, nz) - 1;
    if (u > 0 && u < end1 && v > 0 && v < end2) {
        const double d1 = derivative<Axis1, -1>(first, i, j, k, ny, nz, h);
        const double dd1 = cpml_term(d1, psi1, b1, c1, kap1, flat, u);
        const double d2 = derivative<Axis2, -1>(second, i, j, k, ny, nz, h);
        const double dd2 = cpml_term(d2, psi2, b2, c2, kap2, flat, v);
        out[flat] -= dt * (dd1 - dd2);
    }
    if (mask[flat]) out[flat] = 0.0;
}

template <int Axis1, int Axis2>
__device__ __forceinline__ void electric(
    double* out, const double* first, const double* second, double* psi1, double* psi2,
    const double* b1, const double* c1, const double* kap1,
    const double* b2, const double* c2, const double* kap2,
    const unsigned char* mask, int nx, int ny, int nz, double dt, double h,
    const double* current
) {
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx || j >= ny || k >= nz) return;
    const int flat = (i * ny + j) * nz + k;
    const int u = coord<Axis1>(i, j, k);
    const int v = coord<Axis2>(i, j, k);
    const double d1 = derivative<Axis1, 1>(first, i, j, k, ny, nz, h);
    const double dd1 = cpml_term(d1, psi1, b1, c1, kap1, flat, u);
    const double d2 = derivative<Axis2, 1>(second, i, j, k, ny, nz, h);
    const double dd2 = cpml_term(d2, psi2, b2, c2, kap2, flat, v);
    out[flat] += dt * (dd1 - dd2 - current[flat]);
    // Zero the field after advancing psi, even for masked field values.
    if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1 ||
        k == 0 || k == nz - 1 || mask[flat]) out[flat] = 0.0;
}

#define STEP_ARGS                              \
    double* out, const double* first, const double* second, double* psi1, double* psi2, \
    const double* b1, const double* c1, const double* kap1, \
    const double* b2, const double* c2, const double* kap2, \
    const unsigned char* mask, int nx, int ny, int nz, double dt, double h
#define STEP_VALUES out, first, second, psi1, psi2, b1, c1, kap1, b2, c2, kap2, mask, nx, ny, nz, dt, h
#define MAGNETIC_ENTRY(name, a1, a2) \
    extern "C" __global__ void name(STEP_ARGS) { magnetic<a1, a2>(STEP_VALUES); }
#define ELECTRIC_ENTRY(name, a1, a2) \
    extern "C" __global__ void name(STEP_ARGS, const double* current) { electric<a1, a2>(STEP_VALUES, current); }

MAGNETIC_ENTRY(update_Bx, 1, 2)
MAGNETIC_ENTRY(update_By, 2, 0)
MAGNETIC_ENTRY(update_Bz, 0, 1)
ELECTRIC_ENTRY(update_Ex, 1, 2)
ELECTRIC_ENTRY(update_Ey, 2, 0)
ELECTRIC_ENTRY(update_Ez, 0, 1)
"""


class GpuYee:
    """Use the frozen CPU setup for coefficients, initial state and PEC masks.

    One step advances all magnetic fields, applies their masks and subsequently
    advances the electric fields with the original outer wall and PEC masks.
    The time-dependent scattered PEC tangential drive is applied by the caller.
    """

    block = (16, 8, 1)

    def __init__(self, cp, local):
        # The frozen initializer produces host NumPy arrays. The raw CUDA
        # kernels address C-order device buffers directly.
        self.fields = tuple(cp.asarray(field, dtype=cp.float64, order='C') for field in local.fields)
        self.psi = tuple(cp.asarray(field, dtype=cp.float64, order='C') for field in local.psi)
        currents = tuple(cp.asarray(field, dtype=cp.float64, order='C') for field in (local.jx, local.jy, local.jz))
        coeff = tuple(cp.asarray(field, dtype=cp.float64, order='C') for field in local.coeff)
        self.module = cp.RawModule(code=CUDA_SOURCE, options=('--std=c++11', '--fmad=false'))
        dt, h = np.float64(local.dt), np.float64(local.geom.spacing)
        # Order is (name, accumulated field, first input, second input,
        # first derivative axis, second derivative axis, current array).
        components = (
            ('Bx', 3, 2, 1, 1, 2, None), ('By', 4, 0, 2, 2, 0, None), ('Bz', 5, 1, 0, 0, 1, None),
            ('Ex', 0, 5, 4, 1, 2, currents[0]), ('Ey', 1, 3, 5, 2, 0, currents[1]),
            ('Ez', 2, 4, 3, 0, 1, currents[2]),
        )
        launchers = []
        for index, (name, output, first, second, axis1, axis2, current) in enumerate(components):
            coeff_base = 9 if current is not None else 0
            a, b = coeff_base + 3 * axis1, coeff_base + 3 * axis2
            shape = self.fields[output].shape
            mask = cp.asarray(local.masks[name], dtype=cp.uint8, order='C')
            args = (self.fields[output], self.fields[first], self.fields[second],
                    self.psi[2 * index], self.psi[2 * index + 1], *coeff[a:a + 3], *coeff[b:b + 3],
                    mask, *map(np.int32, shape), dt, h)
            if current is not None:
                args += (current,)
            grid = tuple((n + threads - 1) // threads for n, threads in zip(reversed(shape), self.block))
            launchers.append((self.module.get_function(f'update_{name}'), grid, args))
        self._launchers = tuple(launchers)

    def step(self):
        """Enqueue the magnetic and electric updates on CuPy's current stream."""
        for kernel, grid, args in self._launchers:
            kernel(grid, self.block, args)
