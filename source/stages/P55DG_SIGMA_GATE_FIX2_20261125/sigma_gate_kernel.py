"""Fuse the scalar tail of the original closed Yee flux check."""

import numpy as np


WITNESS_COLUMNS = (
    "telescope_error",
    "telescope_limit",
    "transfer_error",
    "transfer_limit",
    "telescope_ratio",
    "transfer_ratio",
    "frame_bad",
)

CUDA_SOURCE = r"""
// Match the floating-point cupy.maximum used by the original audit.
__device__ __forceinline__ double cupy_maximum(double left, double right) {
    // A CUDA intrinsic avoids requiring the host math.h header in NVRTC.
    return (isnan(left) | isnan(right)) ? __longlong_as_double(0x7ff8000000000000LL)
                                         : max(left, right);
}

extern "C" __global__ void flux_gate_scalars(
        const bool* sigma_finite, const double* sigma_abs_area,
        const double* scattered_flux, const double* incident_flux,
        const double* volume_flux, const double* absolute_scattered_flux,
        const double* sigma_flux, const double* volume_abs_increment, double h2,
        const bool* previous_bad, const double* previous_telescope,
        const double* previous_transfer, bool* bad_out, double* telescope_out,
        double* transfer_out, bool observe, double* witness) {
    const double telescope_error = fabs(*scattered_flux - *volume_flux);
    const double telescope_limit =
        5e-14 * cupy_maximum(*absolute_scattered_flux, *volume_abs_increment * h2);
    const double transfer_error = fabs((*sigma_flux - *incident_flux) - *scattered_flux);
    const double transfer_limit = 5e-14 * (*absolute_scattered_flux + *sigma_abs_area);
    const bool frame_bad = !*sigma_finite | !isfinite(*volume_flux)
                           | (telescope_error > telescope_limit)
                           | (transfer_error > transfer_limit);
    const double telescope_ratio = telescope_error / cupy_maximum(telescope_limit, 1e-300);
    const double transfer_ratio = transfer_error / cupy_maximum(transfer_limit, 1e-300);
    *bad_out = *previous_bad || frame_bad;
    *telescope_out = cupy_maximum(*previous_telescope, telescope_ratio);
    *transfer_out = cupy_maximum(*previous_transfer, transfer_ratio);
    if (observe) {
        witness[0] = telescope_error;
        witness[1] = telescope_limit;
        witness[2] = transfer_error;
        witness[3] = transfer_limit;
        witness[4] = telescope_ratio;
        witness[5] = transfer_ratio;
        witness[6] = static_cast<double>(frame_bad);
    }
}
"""


class FusedFluxGate:
    """Keep the original reductions and produce independent updated audit scalars."""

    def __init__(self, cp):
        self.cp = cp
        self.kernel = cp.RawKernel(
            CUDA_SOURCE, "flux_gate_scalars",
            # CuPy adds its own single-precision FTZ option. The audit uses FP64.
            options=("--std=c++11", "--fmad=false"),
        )

    def apply(self, sigma, area, scattered_flux, incident_flux, volume_flux,
              absolute_scattered_flux, sigma_flux, volume_abs_increment, h2,
              bad, max_telescope, max_transfer, *, witness=None):
        cp = self.cp
        if (sigma.ndim != 1 or sigma.shape != area.shape
                or sigma.dtype != np.float64 or area.dtype != np.float64):
            raise ValueError("Expected the original FP64 sigma and area arrays")
        sigma_abs_area = cp.sum(cp.abs(sigma) * area)
        sigma_finite = cp.all(cp.isfinite(sigma))
        return self.apply_reduced(
            sigma_finite, sigma_abs_area, scattered_flux, incident_flux, volume_flux,
            absolute_scattered_flux, sigma_flux, volume_abs_increment, h2,
            bad, max_telescope, max_transfer, witness=witness,
        )

    def apply_reduced(self, sigma_finite, sigma_abs_area, scattered_flux, incident_flux,
                      volume_flux, absolute_scattered_flux, sigma_flux, volume_abs_increment,
                      h2, bad, max_telescope, max_transfer, *, witness=None):
        cp = self.cp
        float_inputs = (sigma_abs_area, scattered_flux, incident_flux, volume_flux,
                        absolute_scattered_flux, sigma_flux, volume_abs_increment,
                        max_telescope, max_transfer)
        if any(value.shape != () or value.dtype != np.float64 for value in float_inputs):
            raise ValueError("Expected the original FP64 device scalars")
        if any(value.shape != () or value.dtype != np.bool_ for value in (sigma_finite, bad)):
            raise ValueError("Expected boolean device scalars for the audit")
        if witness is not None and (
            witness.shape != (len(WITNESS_COLUMNS),) or witness.dtype != np.float64
            or not witness.flags.c_contiguous
        ):
            raise ValueError("Expected a contiguous FP64 buffer for the frame diagnostics")
        bad_out = cp.empty((), dtype=cp.bool_)
        telescope_out = cp.empty((), dtype=cp.float64)
        transfer_out = cp.empty((), dtype=cp.float64)
        observe = witness is not None
        # The final pointer is only used when diagnostics have been requested.
        self.kernel(
            (1,), (1,),
            (sigma_finite, sigma_abs_area, scattered_flux, incident_flux, volume_flux,
             absolute_scattered_flux, sigma_flux, volume_abs_increment, np.float64(h2),
             bad, max_telescope, max_transfer, bad_out, telescope_out, transfer_out,
             np.bool_(observe), witness if observe else telescope_out),
        )
        return bad_out, telescope_out, transfer_out
