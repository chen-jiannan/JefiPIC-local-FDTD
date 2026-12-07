"""One FP64 CUDA gather for the original staggered half-current extraction."""

from math import prod

import numpy as np


CUDA_SOURCE = r"""
__device__ __forceinline__ double tangent(
    const double* field, const int* gather, int rows, int row
) {
    const double near_pair = field[gather[row]] + field[gather[rows + row]];
    const double far_pair = field[gather[2 * rows + row]] + field[gather[3 * rows + row]];
    const double near_value = 0.5 * near_pair;
    const double far_value = 0.5 * far_pair;
    return 1.5 * near_value - 0.5 * far_value;
}

extern "C" __global__ void surface_half_current(
    const double* Bx, const double* By, const double* Bz,
    const int* plan, const double* normals, int rows, double* half_current
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const int normal_axis = plan[row];
    const int* first = plan + rows;
    const int* second = plan + 5 * rows;
    double bx = 0.0, by = 0.0, bz = 0.0;
    if (normal_axis == 0) {
        by = tangent(By, first, rows, row);
        bz = tangent(Bz, second, rows, row);
    } else if (normal_axis == 1) {
        bx = tangent(Bx, first, rows, row);
        bz = tangent(Bz, second, rows, row);
    } else {
        bx = tangent(Bx, first, rows, row);
        by = tangent(By, second, rows, row);
    }

    // Keep the two cross-product terms and their subtraction in original order.
    const int output = 3 * row;
    const double nx = normals[output], ny = normals[output + 1], nz = normals[output + 2];
    half_current[output]     = ny * bz - nz * by;
    half_current[output + 1] = nz * bx - nx * bz;
    half_current[output + 2] = nx * by - ny * bx;
}
"""


class FusedHalfCurrent:
    """Reuse all six original face gathers and return scattered n x B."""

    threads = 128

    def __init__(self, surface):
        cp = surface.cp
        self.cp = cp
        self.count = int(surface.count)
        self.b_shapes = tuple(tuple(shape) for shape in surface.b_shapes)
        max_int = np.iinfo(np.int32).max
        if (not 0 < self.count <= max_int // 9 or len(self.b_shapes) != 3
                or any(len(shape) != 3 or min(shape) <= 0 or prod(shape) > max_int
                       for shape in self.b_shapes)):
            raise ValueError('Expected three original C-order magnetic Yee shapes within int32 indexing')
        if len(surface.slices) != 6 or len(surface.half_b) != 6:
            raise ValueError('Expected the original six Cartesian surface faces')
        normals = cp.asnumpy(surface.normals)
        if normals.shape != (self.count, 3) or normals.dtype != np.float64:
            raise ValueError('Expected normalized FP64 Cartesian surface normals')

        # Store each of the eight frozen index arrays as a contiguous row so
        # neighboring surface threads read adjacent indices.
        plan = np.empty((9, self.count), dtype=np.int32)
        previous_stop = 0
        for face, (face_slice, vectors) in enumerate(zip(surface.slices, surface.half_b)):
            if (face_slice.start != previous_stop or face_slice.stop is None
                    or not previous_stop < face_slice.stop <= self.count
                    or face_slice.step not in (None, 1)):
                raise ValueError('Original surface face rows must be contiguous and exhaustive')
            axis, side = divmod(face, 2)
            normal = np.zeros(3, dtype=np.float64)
            normal[axis] = 1.0 if side else -1.0
            if not np.all(normals[face_slice] == normal):
                raise ValueError('Frozen face normal disagrees with its Cartesian axis and side')
            expected_components = tuple(component for component in range(3) if component != axis)
            if tuple(vector[0] for vector in vectors) != expected_components:
                raise ValueError('Original face tangential magnetic component order differs')
            plan[0, face_slice] = axis
            face_count = face_slice.stop - face_slice.start
            for vector_number, (component, *device_indices) in enumerate(vectors):
                if len(device_indices) != 4:
                    raise ValueError('Expected two near and two far indices per magnetic component')
                for sample_number, device_index in enumerate(device_indices):
                    indices = cp.asnumpy(device_index)
                    if (indices.shape != (face_count,) or indices.dtype != np.int32
                            or np.any(indices < 0) or np.any(indices >= prod(self.b_shapes[component]))):
                        raise ValueError('Invalid frozen staggered magnetic gather indices')
                    plan[1 + 4 * vector_number + sample_number, face_slice] = indices
            previous_stop = face_slice.stop
        if previous_stop != self.count:
            raise ValueError('Incomplete frozen surface face coverage')

        self.plan = cp.asarray(plan)
        self.normals = cp.asarray(normals, order='C')
        self.rows = np.int32(self.count)
        self.grid = ((self.count + self.threads - 1) // self.threads,)
        self.kernel = cp.RawKernel(CUDA_SOURCE, 'surface_half_current', options=('--std=c++11', '--fmad=false'))

    def __call__(self, fields):
        if len(fields) != 6:
            raise ValueError('Expected six original Yee field slots')
        magnetic = tuple(fields[3:])
        if any(not isinstance(field, self.cp.ndarray) or field.shape != shape
               or field.dtype != np.float64 or not field.flags.c_contiguous
               for field, shape in zip(magnetic, self.b_shapes)):
            raise ValueError('Expected three C-contiguous FP64 fields on the frozen magnetic Yee grid')
        out = self.cp.empty((self.count, 3), dtype=self.cp.float64)
        self.kernel(self.grid, (self.threads,), (*magnetic, self.plan, self.normals, self.rows, out))
        return out
