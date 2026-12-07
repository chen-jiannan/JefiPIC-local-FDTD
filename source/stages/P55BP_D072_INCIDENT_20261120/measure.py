"""Same-clock total-field agreement gate for the two-distance benchmark."""

import numpy as np


DISTANCES = ('D032', 'D072')
CHANNELS = {'E': slice(0, 3), 'B': slice(3, 6),
            **dict(zip(('Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz'), range(6)))}


def require(data, name, shape):
    values = np.asarray(data[name])
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f'{name} must be finite with shape {shape}; got {values.shape}')
    return values


def sample(raw, branch, requested, dt_s):
    """Normalize a verified integer output clock, then apply common linear sampling."""
    actual_t = np.asarray(raw['field_t_s'], dtype=np.float64)
    if actual_t.ndim != 1 or len(actual_t) < 2 or not np.isfinite(actual_t).all():
        raise ValueError('Expected at least two finite field output times')
    count = len(actual_t)
    if 'steps' in branch and count != int(branch['steps']) + 1:
        raise ValueError(f'Solver captured {count} frames, expected {int(branch["steps"]) + 1}')
    reference_t = np.arange(count) * dt_s
    if np.any(np.diff(actual_t) <= 0.) or not np.allclose(actual_t, reference_t, atol=5e-21, rtol=0.):
        raise ValueError('Solver field clock changed relative to the common integer-step clock')
    points = require(raw, 'point_m', (1, 3))
    registered = np.asarray(branch['probes_m'])
    if registered.shape != points.shape or not np.allclose(points, registered, rtol=0., atol=5e-15):
        raise ValueError('Solver probe differs from the registered observation point')
    if requested[0] < reference_t[0] or requested[-1] > reference_t[-1]:
        raise ValueError('Requested distance-aligned observation times exceed solver history')
    particles = require(raw, 'counts', (count, 2))
    if (np.any(particles <= 0) or np.any(particles != np.floor(particles))
            or not np.array_equal(particles, np.broadcast_to(particles[0], particles.shape))):
        raise ValueError('Both particle populations must remain complete at every observation frame')
    if 'particles_per_species' in branch and np.any(particles[0] != branch['particles_per_species']):
        raise ValueError('Observed particle count differs from the registered matched population')
    fields = require(raw, 'fields_SI', (count, 1, 6))
    right = np.clip(np.searchsorted(reference_t, requested, side='right'), 1, count - 1)
    left = right - 1
    fraction = (requested - reference_t[left]) / (reference_t[right] - reference_t[left])
    result = fields[left] + fraction[:, None, None] * (fields[right] - fields[left])
    clock = dict(native_frame_count=count, native_time_bounds_s=[float(actual_t[0]), float(actual_t[-1])],
                 largest_native_clock_roundoff_s=float(np.max(np.abs(actual_t - reference_t))),
                 requested_frame_count=len(requested), requested_time_bounds_s=[float(requested[0]), float(requested[-1])],
                 enclosing_native_steps=[int(left[0]), int(right[-1])], particle_counts=particles[0].tolist(),
                 probe_m=points[0].tolist(), dt_s=float(dt_s))
    return result, clock


def compare(candidate, reference):
    metrics = {}
    for name, section in CHANNELS.items():
        a, b = candidate[..., section], reference[..., section]
        error = a - b
        norm = float(np.linalg.norm(error))
        scale = float(np.linalg.norm(b))
        units = 'V/m' if name.startswith('E') else 'T'
        metrics[name] = dict(units=units, relative_L2=norm / scale if scale else None,
                             difference_L2_SI=norm, reference_L2_SI=scale,
                             candidate_L2_SI=float(np.linalg.norm(a)),
                             max_absolute_difference_SI=float(np.max(np.abs(error))),
                             absolute_RMS_SI=float(np.sqrt(np.mean(error**2))),
                             reference_RMS_SI=float(np.sqrt(np.mean(b**2))))
    return metrics


def meets(metrics, target):
    return all(metrics[c]['relative_L2'] is not None and metrics[c]['relative_L2'] <= target
               for c in ('E', 'B'))


def accuracy(cfg, raw_jefi, raw_wx, raw_ref=None):
    """Return checked gate, audit, and aligned total-field waveforms in SI units."""
    target = float(cfg.get('accuracy_target_rel_l2', cfg.get('relative_target', .05)))
    if not 0. < target < 1.:
        raise ValueError('Invalid shared relative-L2 target')
    pair_limit = 2. * target / (1. - target)
    traces = {'jefi': raw_jefi, 'warpx_coarse': raw_wx}
    if raw_ref is not None:
        traces['warpx_refined'] = raw_ref
    for name, trace in traces.items():
        if set(trace) != set(DISTANCES):
            raise ValueError(f'{name} must contain both predeclared distances {DISTANCES}')
    report = dict(relative_L2_target=target, necessary_coarse_pair_bound=pair_limit, distances={},
                  field_scope='total E/B on common physical sample times, with no fitted amplitude or delay',
                  reference_scope='WarpX refinement is an operational comparison reference with one grid-sensitivity '
                                  'check. The two methods share initial conditions and may evolve distinct trajectories.',
                  sampling='piecewise linear from the same verified uniform field output grid',
                  gate_components=['vector E', 'vector B'],
                  necessary_condition='If both solvers are within eps of one nonzero reference, the pair distance '
                                      'divided by the coarse solution norm is <= 2 eps / (1 - eps).')
    arrays = {}
    plausible = True
    paired = raw_ref is not None
    common_dt = None
    for distance in DISTANCES:
        branch = cfg['branches'][distance]
        dt_s = float(branch.get('dt_s', cfg.get('dt_s', 0.)))
        if not np.isfinite(dt_s) or dt_s <= 0.:
            raise ValueError('Missing registered positive field time step')
        if common_dt is not None and dt_s != common_dt:
            raise ValueError('Changing distance must preserve the common field time step')
        common_dt = dt_s
        requested = np.asarray(cfg['sample_times_s'][distance], dtype=np.float64)
        if (requested.shape != (164,) or not np.isfinite(requested).all()
                or not np.allclose(np.diff(requested), dt_s, rtol=0., atol=5e-21)):
            raise ValueError('Expected exactly 164 distance-aligned samples at the common interval')
        arrays[f'{distance}_time_s'] = requested
        arrays[f'{distance}_point_m'] = np.asarray(branch['probes_m'])
        models, clocks = {}, {}
        for name, trace in traces.items():
            models[name], clocks[name] = sample(trace[distance], branch, requested, dt_s)
            arrays[f'{distance}_{name}_total_SI'] = models[name]
        if len({tuple(c['particle_counts']) for c in clocks.values()}) != 1:
            raise ValueError(f'Cross-solver counts differ at {distance}')
        pair = compare(models['jefi'], models['warpx_coarse'])
        possible = meets(pair, pair_limit)
        plausible = plausible and possible
        row = dict(window=clocks, jefi_vs_WarpX_coarse=pair, necessary_coarse_pair_bound_met=possible,
                   paired_accuracy_gate=False)
        if 'warpx_refined' in models:
            jefi = compare(models['jefi'], models['warpx_refined'])
            coarse = compare(models['warpx_coarse'], models['warpx_refined'])
            row.update(jefi_vs_WarpX_refined=jefi, WarpX_coarse_vs_refined=coarse,
                       paired_accuracy_gate=meets(jefi, target) and meets(coarse, target))
        paired = paired and row['paired_accuracy_gate']
        report['distances'][distance] = row
    if paired:
        status = 'PAIRED_TOTAL_FIELD_OPERATIONAL_GATE_MET'
    elif raw_ref is not None:
        status = 'PAIRED_TOTAL_FIELD_OPERATIONAL_GATE_NOT_MET'
    elif plausible:
        status = 'REFINED_REFERENCE_NEEDED'
    else:
        status = 'COARSE_PAIR_BOUND_NOT_MET'
    report.update(status=status, run_refinement_plausible=bool(plausible), paired_accuracy_gate=bool(paired),
                  refined_reference_available=raw_ref is not None)
    return report, arrays
