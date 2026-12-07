"""Unfiltered waveform and signed surface-term diagnostics for P55FJ."""

import numpy as np


COMPONENTS = ("Ex", "Ey", "Ez", "Bx", "By", "Bz")
FACE_NAMES = ("xlo", "xhi", "ylo", "yhi", "zlo", "zhi")
TERM_NAMES = ("electric_1_over_R2", "electric_derivative_1_over_R",
              "magnetic_1_over_R2", "magnetic_derivative_1_over_R")
FIELD_METRIC_NAMES = ("E", "Ez", "Ex", "Ey", "E_xy", "B", "Bx", "By", "Bz")
_GROUPS = (slice(0, 3), slice(2, 3), slice(0, 1), slice(1, 2), slice(0, 2),
           slice(3, 6), slice(3, 4), slice(4, 5), slice(5, 6))
_TERM_OBSERVABLES = ("E", "Ez", "Ex", "Ey", "E_xy", "B")
ELECTRIC_RELATIVE_L2_TARGET = 0.05
DIAGNOSTIC_FREQUENCY_HZ = 50e9


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def _clock(times_s):
    time = np.asarray(times_s, dtype=np.float64)
    if time.ndim != 1 or len(time) < 4 or not np.isfinite(time).all():
        raise ValueError("Expected at least four finite time samples on a single clock")
    dt = float((time[-1] - time[0]) / (len(time) - 1))
    if dt <= 0 or not np.allclose(np.diff(time), dt, rtol=2e-10, atol=0):
        raise ValueError("Spectral diagnostic requires a strictly increasing uniform clock")
    return time, dt


def _waveform(fields, nframes):
    wave = np.asarray(fields, dtype=np.float64)
    if wave.shape != (nframes, 6) or not np.isfinite(wave).all():
        raise ValueError("Expected one finite (Ex,Ey,Ez,Bx,By,Bz) row per time sample")
    return wave


def _term_array(terms, nframes):
    arr = np.asarray(terms, dtype=np.float64)
    if arr.shape != (nframes, 6, 4, 6) or not np.isfinite(arr).all():
        raise ValueError("Expected finite surface terms with shape (time, face=6, term=4, component=6)")
    return arr


def _spectral_coefficients(values, dt):
    """Linearly detrended, Hann-windowed one-sided DFT coefficients."""
    frames = len(values)
    trend = np.column_stack((np.ones(frames), np.linspace(-1, 1, frames)))
    res = values - trend @ np.linalg.lstsq(trend, values, rcond=None)[0]
    # Avoid reporting a spectral fraction on floating-point detrending noise
    # when a trace is identically constant or linear.
    zero = np.linalg.norm(res, axis=0) <= 64 * np.finfo(float).eps * np.linalg.norm(values, axis=0)
    res[:, zero] = 0.0
    coefficients = np.fft.rfft(res * np.hanning(frames)[:, None], axis=0)
    coefficients[1:(-1 if frames % 2 == 0 else None)] *= np.sqrt(2.0)
    bins_hz = np.fft.rfftfreq(frames, dt)
    return coefficients, bins_hz


def waveform_metrics(candidate, reference, times_s):
    """Use the full supplied time window for every primary E and Ez metric."""
    times, dt = _clock(times_s)
    cand = _waveform(candidate, len(times))
    ref = _waveform(reference, len(times))
    error = cand - ref
    coefficients, bins_hz = _spectral_coefficients(error, dt)
    power = np.abs(coefficients)**2
    high = bins_hz >= DIAGNOSTIC_FREQUENCY_HZ
    metrics = {}
    for name, group in zip(FIELD_METRIC_NAMES, _GROUPS):
        d = error[:, group]
        r = ref[:, group]
        ref_norm = np.linalg.norm(r)
        spectrum = power[:, group].sum(axis=1)
        total_power = spectrum.sum()
        metrics[name] = {
            "relative_L2": _ratio(np.linalg.norm(d), ref_norm),
            "reference_RMS_SI": float(ref_norm / np.sqrt(r.size)),
            "candidate_RMS_SI": float(np.sqrt(np.mean(cand[:, group]**2))),
            "absolute_RMS_difference_SI": float(np.sqrt(np.mean(d**2))),
            "max_absolute_difference_SI": float(np.max(np.abs(d))),
            "detrended_Hann_error_power_fraction_ge_50_GHz": _ratio(spectrum[high].sum(), total_power),
            "dominant_detrended_Hann_error_bin_Hz": float(bins_hz[np.argmax(spectrum)]) if total_power else None,
        }
    electric_sq = np.sum(error[:, :3]**2, axis=0)
    metrics["E_error_squared_component_fractions"] = {
        name: _ratio(value, electric_sq.sum()) for name, value in zip(COMPONENTS[:3], electric_sq)
    }
    metrics["E_error_squared_transverse_fraction"] = _ratio(electric_sq[:2].sum(), electric_sq.sum())
    metrics["E_Ez_each_below_5percent"] = all(
        (metrics[name]["relative_L2"] is not None and metrics[name]["relative_L2"] < ELECTRIC_RELATIVE_L2_TARGET)
        for name in ("E", "Ez")
    )
    return metrics


def _partitions(terms, include_individual=False):
    nframes = len(terms)
    by_term = terms.sum(axis=1)
    yield "faces", FACE_NAMES, terms.sum(axis=2)
    yield "sheet_and_kernel", TERM_NAMES, by_term
    yield "kernel_orders", ("non_derivative_1_over_R2", "time_derivative_1_over_R"), np.stack(
        (by_term[:, 0] + by_term[:, 2], by_term[:, 1] + by_term[:, 3]), axis=1
    )
    if include_individual:
        names = tuple(f"{face}/{term}" for face in FACE_NAMES for term in TERM_NAMES)
        yield "face_by_sheet_and_kernel", names, terms.reshape(nframes, 24, 6)


def term_metrics(terms, times_s):
    """Summed-field RMS and cancellation on each exhaustive term partition."""
    times, dt = _clock(times_s)
    terms = _term_array(terms, len(times))
    report = {}
    for partition, names, values in _partitions(terms, include_individual=True):
        coeff, bins_hz = _spectral_coefficients(values.reshape(len(times), -1), dt)
        high = coeff[bins_hz >= DIAGNOSTIC_FREQUENCY_HZ].reshape(-1, len(names), 6)
        group_data = {}
        for field, group in zip(FIELD_METRIC_NAMES, _GROUPS):
            if field not in _TERM_OBSERVABLES:
                continue
            parts = values[..., group]
            total = parts.sum(axis=1)
            count = np.sqrt(total.size)
            norms = np.linalg.norm(parts, axis=(0, 2))
            norm_sum = np.linalg.norm(total)
            part_high = high[..., group]
            total_high = part_high.sum(axis=1)
            total_high_sq = np.sum(np.abs(total_high)**2)
            signed = np.einsum("fpc,fc->p", part_high.conj(), total_high).real
            group_data[field] = {
                "summed_waveform_RMS_SI": float(norm_sum / count),
                "net_to_sum_of_part_norms": _ratio(norm_sum, norms.sum()),
                "part_waveform_RMS_SI": {name: float(norm / count) for name, norm in zip(names, norms)},
                "detrended_Hann_band_ge_50_GHz": {
                    "net_to_sum_of_part_norms": _ratio(
                        np.sqrt(total_high_sq), np.linalg.norm(part_high, axis=(0, 2)).sum()
                    ),
                    "signed_share_of_summed_projected_high_band": {
                        name: _ratio(value, total_high_sq) for name, value in zip(names, signed)
                    },
                },
            }
        report[partition] = group_data
    return report


def attribution_metrics(cubic_terms, linear_terms, cubic, linear, reference, times_s):
    """Compare partitions of the interpolation change on one shared reference.

    Each part's signed share is its scalar product with the cubic-minus-linear
    change divided by that change's squared norm. For reference-error change
    the scalar product is with the sum of the two residuals and is normalized
    by the reference squared norm. In both cases contributions add across an
    exhaustive partition. They do not constitute standalone physical errors.
    """
    times, _ = _clock(times_s)
    first = _waveform(cubic, len(times))
    second = _waveform(linear, len(times))
    ref = _waveform(reference, len(times))
    cparts = _term_array(cubic_terms, len(times))
    lparts = _term_array(linear_terms, len(times))
    delta = first - second
    first_error = first - ref
    second_error = second - ref
    residual_sum = first_error + second_error

    report = {}
    for partition, names, values in _partitions(cparts - lparts, include_individual=True):
        group_data = {}
        for field, group in zip(FIELD_METRIC_NAMES, _GROUPS):
            if field not in _TERM_OBSERVABLES:
                continue
            d = delta[:, group]
            r = ref[:, group]
            s = residual_sum[:, group]
            parts = values[:, :, group]
            delta_sq = np.sum(d**2)
            ref_sq = np.sum(r**2)
            rms_count = np.sqrt(r.size)
            # Dot products integrate over the same time samples/components.
            signed = np.einsum("tpc,tc->p", parts, d)
            signed_error = np.einsum("tpc,tc->p", parts, s)
            magnitudes = np.linalg.norm(parts, axis=(0, 2))
            group_data[field] = {
                "partition_sum_vs_cubic_minus_linear_RMS_SI": float(
                    np.linalg.norm(parts.sum(axis=1) - d) / rms_count
                ),
                "cubic_minus_linear_RMS_SI": float(np.sqrt(delta_sq) / rms_count),
                "net_to_sum_of_part_delta_norms": _ratio(np.sqrt(delta_sq), magnitudes.sum()),
                "cubic_minus_linear_squared_relative_error_change": _ratio(
                    np.sum(d * s), ref_sq
                ),
                "parts": {
                    name: {
                        "cubic_minus_linear_RMS_SI": float(magnitude / rms_count),
                        "signed_share_of_cubic_minus_linear": _ratio(projection, delta_sq),
                        "signed_squared_relative_error_change": _ratio(error_projection, ref_sq),
                    }
                    for name, magnitude, projection, error_projection in zip(names, magnitudes, signed, signed_error)
                },
            }
        report[partition] = group_data
    return report
