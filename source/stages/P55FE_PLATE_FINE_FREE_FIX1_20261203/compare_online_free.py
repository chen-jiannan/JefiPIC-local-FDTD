"""Compare the thin-plate 60-cubed FREE run against its sealed FREE evidence."""

import json
from pathlib import Path

import numpy as np


STEPS = 778
SOURCE_STEPS = np.arange(153, 453)
CHECKPOINTS = (187, 274, 405)
COUNTS = (28112, 14056)
SPECIES = ('electrons', 'ions')
FIELD_COMPONENTS = ('Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz')
CHANNELS = {'E': slice(0, 3), 'B': slice(3, 6),
            **{name: index for index, name in enumerate(FIELD_COMPONENTS)}}
METHODS = ('JefiPIC_20', 'JefiPIC_60', 'WarpX_168')


def read_array(bank, key, shape):
    values = bank[key]
    if values.shape != shape or values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError(f'Unexpected FP64 shape or nonfinite entries for {key}: {values.shape}')
    return values


def interpolate(clock, samples, times):
    """Reuse the original P55ET component-wise linear window alignment."""
    if (clock.ndim != 1 or times.ndim != 1 or len(clock) != len(samples)
            or np.any(np.diff(clock) <= 0.) or np.any(np.diff(times) <= 0.)
            or times[0] < clock[0] or times[-1] > clock[-1]):
        raise ValueError('Physical-time interpolation would exceed the original support')
    columns = samples.reshape(len(clock), -1)
    return np.stack([np.interp(times, clock, col) for col in columns.T], axis=1).reshape(
        (len(times),) + samples.shape[1:])


def metrics(candidate, reference):
    difference = candidate - reference
    denominator = float(np.linalg.norm(reference.ravel()))
    return dict(
        candidate_temporal_mean=np.asarray(np.mean(candidate, axis=0)).tolist(),
        reference_temporal_mean=np.asarray(np.mean(reference, axis=0)).tolist(),
        signed_temporal_mean_difference=np.asarray(np.mean(difference, axis=0)).tolist(),
        relative_L2=float(np.linalg.norm(difference.ravel()) / denominator) if denominator else None,
        absolute_RMS=float(np.sqrt(np.mean(difference**2))),
        reference_RMS=float(np.sqrt(np.mean(reference**2))),
        maximum_absolute_difference=float(np.max(np.abs(difference))),
    )


def compare_with_warpx(values):
    coarse, fine, warp = values
    coarse_metrics, fine_metrics = metrics(coarse, warp), metrics(fine, warp)
    before = coarse_metrics['absolute_RMS']
    coarse_rel, fine_rel = coarse_metrics['relative_L2'], fine_metrics['relative_L2']
    return dict(coarse_minus_WarpX=coarse_metrics, fine_minus_WarpX=fine_metrics,
                fine_minus_coarse=metrics(fine, coarse),
                relative_L2_drop_percentage_points=100.*(coarse_rel-fine_rel) if coarse_rel is not None else None,
                paired_RMS_drop_fraction=(1. - fine_metrics['absolute_RMS']/before) if before else None)


def field_components(values):
    return {key: compare_with_warpx(values[..., selection]) for key, selection in CHANNELS.items()}


def particle_components(values):
    return dict(z=compare_with_warpx(values[..., 2]), xyz=compare_with_warpx(values))


def phase_windows(clock, drive_end):
    ends = [(0., drive_end, 'drive_on'), (drive_end, 250.e-12, 'post_drive_to_250ps'),
            (250.e-12, 300.e-12, '250_to_300ps'), (300.e-12, 350.e-12, '300_to_350ps'),
            (350.e-12, np.inf, '350ps_to_end')]
    windows = {'all_sampled': np.ones(len(clock), dtype=np.bool_)}
    for left, right, key in ends:
        mask = (clock >= left) & (clock < right)
        if np.any(mask):
            windows[key] = mask
    return windows


def calculate_clocks(cfg, near, old, new, warp, times):
    dt = float(cfg['dt_s'])
    n = int(cfg['particles_per_species'])
    if (dt != 8.024305006443627e-13 or int(cfg['steps']) != STEPS or n != sum(COUNTS)
            or times.shape != (164,) or times.dtype != np.float64 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0.) or near.shape != (3, 3) or not np.isfinite(near).all()):
        raise ValueError('The original thin-plate population, clock or probe catalogue differs')
    far = np.asarray(cfg['probes_m'])
    for bank, size, sample_dt, points in ((old, STEPS, dt, far), (new, STEPS, dt, far),
                                           (warp, 2*STEPS, dt/2., np.concatenate((far, near)))):
        count = bank['counts']
        if count.shape != (size+1, 2) or not np.all(count == n):
            raise ValueError('A FREE arm did not preserve all particles through the final step')
        np.testing.assert_allclose(read_array(bank, 'point_m', points.shape), points, rtol=0., atol=2e-15)
        np.testing.assert_allclose(read_array(bank, 'field_t_s', (size+1,)), np.arange(size+1)*sample_dt,
                                   rtol=0., atol=3e-24)
        np.testing.assert_allclose(read_array(bank, 'momentum_t_s', (size,)), (np.arange(size)+.5)*sample_dt,
                                   rtol=0., atol=3e-24)
        read_array(bank, 'momentum_kg_m_s', (size, 2, 3))
        read_array(bank, 'fields_SI', (size+1, len(points), 6))
    for bank in (old, new):
        np.testing.assert_allclose(read_array(bank, 'near_point_m', (3, 3)), near, rtol=0., atol=2e-15)
        np.testing.assert_allclose(read_array(bank, 'near_t_s', (STEPS,)), np.arange(STEPS)*dt,
                                   rtol=0., atol=3e-24)
        read_array(bank, 'near_fields_SI', (STEPS, 3, 6))
    if not np.array_equal(new['lobe_particle_counts_per_species'], COUNTS):
        raise ValueError('The original two ellipsoid cohort counts differ')
    lobe_momentum = read_array(new, 'lobe_momentum_kg_m_s', (STEPS, 2, 2, 3))
    dipoles = read_array(new, 'lobe_dipole_C_m', (STEPS+1, 2, 3))
    residual = np.abs(np.sum(lobe_momentum, axis=1) - new['momentum_kg_m_s'])
    if not np.allclose(lobe_momentum.sum(axis=1), new['momentum_kg_m_s'], rtol=1.e-12, atol=1.e-29):
        raise ValueError('Fine online lobe momentum does not sum to its native whole-cloud recording')
    if np.max(np.abs(dipoles[0])) > 1.e-25:
        raise ValueError('The neutral paired initial particles do not produce zero lobe dipoles')
    return far, lobe_momentum, dipoles, np.max(residual, axis=0)


def archived_lobes(cfg, bank, new, dipoles, old_total, warp_total):
    dt = cfg['dt_s']
    n = len(SOURCE_STEPS)
    clock = read_array(bank, 'times_s', (n,))
    if (not np.array_equal(bank['coarse_steps'], SOURCE_STEPS)
            or not np.array_equal(bank['method_names'], ('G4', 'WarpX'))
            or not np.array_equal(bank['species_names'], SPECIES)
            or not np.array_equal(bank['lobe_particle_counts_per_species'], COUNTS)
            or not np.array_equal(bank['axis_names'], ('x', 'y', 'z'))):
        raise ValueError('Archived P55EZ integer-clock or particle cohort metadata differs')
    np.testing.assert_allclose(clock, SOURCE_STEPS*dt, rtol=0., atol=3e-24)
    p = read_array(bank, 'momentum_kg_m_s', (n, 2, 2, 2, 3))
    d = read_array(bank, 'electric_dipole_C_m', (n, 2, 2, 3))
    if not np.array_equal(new['lobe_matched_coarse_steps'], SOURCE_STEPS):
        raise ValueError('Fine online reconstructed lobe momenta use a different P55EZ integer clock')
    fine_p = read_array(new, 'lobe_reconstructed_momentum_kg_m_s', (n, 2, 2, 3))
    lobe_p = np.stack((p[:, 0], fine_p, p[:, 1]))
    lobe_dipole = np.stack((d[:, 0], dipoles[SOURCE_STEPS], d[:, 1]))
    # P55EZ lobe momentum is reconstructed from five centered positions,
    # while the solver-native momenta are advanced on staggered half steps.
    # Report this clock/stencil impact on sums separately from cross-code gaps.
    check = {}
    for index, (name, native) in enumerate(zip(METHODS, (old_total, new, warp_total))):
        measured = lobe_p[index].sum(axis=1)
        direct = interpolate(native['momentum_t_s'], native['momentum_kg_m_s'], clock)
        check[name] = {species: {
            'z': metrics(measured[:, s, 2], direct[:, s, 2]),
            'xyz': metrics(measured[:, s], direct[:, s]),
        } for s, species in enumerate(SPECIES)}
    return clock, lobe_p, lobe_dipole, check


def summarize_lobes(clock, lobe_p, lobe_dipole, drive_end):
    windows, points = {}, {}
    for name, use in phase_windows(clock, drive_end).items():
        windows[name] = dict(samples=int(np.count_nonzero(use)), span_s=clock[use][[0, -1]].tolist(),
            lobes={f'lobe_{lobe}': dict(momentum={
                species: particle_components(lobe_p[:, use, lobe, s]) for s, species in enumerate(SPECIES)},
                dipole=particle_components(lobe_dipole[:, use, lobe])) for lobe in range(2)},
            combined_dipole=particle_components(lobe_dipole[:, use].sum(axis=2)))
    for n in CHECKPOINTS:
        row = int(n-SOURCE_STEPS[0])
        dp = lobe_p[:, row]
        dd = lobe_dipole[:, row]
        points[str(n)] = dict(time_s=float(clock[row]), method_order=list(METHODS),
            lobe_species_momentum_kg_m_s=dp.tolist(), lobe_dipole_C_m=dd.tolist(),
            fine_minus_WarpX_momentum_kg_m_s=(dp[1]-dp[2]).tolist(),
            coarse_minus_WarpX_momentum_kg_m_s=(dp[0]-dp[2]).tolist(),
            fine_minus_WarpX_dipole_C_m=(dd[1]-dd[2]).tolist(),
            coarse_minus_WarpX_dipole_C_m=(dd[0]-dd[2]).tolist())
    return windows, points


def compare_online_free(data, fine_path, out):
    """Produce compact original-clock overlays and grouped FREE diagnostics."""
    cfg, times, near = data['cfg'], np.asarray(data['times']), np.asarray(data['near'])
    old = data['reference']['G4_FREE']['observables']
    warp = data['reference']['WARPX_FREE']['observables']
    with np.load(fine_path, allow_pickle=False) as bank:
        new = dict(bank)
    point, new_lobe_p, new_dipoles, sum_residual = calculate_clocks(cfg, near, old, new, warp, times)
    far = np.stack([interpolate(x['field_t_s'], x['fields_SI'][:, :1], times) for x in (old, new, warp)])
    far_metrics = field_components(far)
    near_clock = new['near_t_s']
    near_fields = np.stack((interpolate(old['near_t_s'], old['near_fields_SI'], near_clock),
                            new['near_fields_SI'], interpolate(warp['field_t_s'], warp['fields_SI'][:, 1:], near_clock)))
    near_metrics = {f'probe_{i+1}': field_components(near_fields[:, :, i, :]) for i in range(len(near))}
    momentum_clock = new['momentum_t_s']
    momentum = np.stack([interpolate(x['momentum_t_s'], x['momentum_kg_m_s'], momentum_clock)
                         for x in (old, new, warp)])
    drive_end = float(cfg['drive_duration_s'])
    total = {name: dict(samples=int(np.count_nonzero(use)), span_s=momentum_clock[use][[0, -1]].tolist(),
                        species={species: particle_components(momentum[:, use, s])
                                 for s, species in enumerate(SPECIES)})
             for name, use in phase_windows(momentum_clock, drive_end).items()}
    source_clock, lp, ld, sum_checks = archived_lobes(cfg, data['kinematics'], new, new_dipoles, old, warp)
    groups, points = summarize_lobes(source_clock, lp, ld, drive_end)
    far_gate = {name: {channel: (far_metrics[channel][name]['relative_L2'] is not None and
                                  far_metrics[channel][name]['relative_L2'] < .05)
                       for channel in ('E', 'Ez')} for name in ('coarse_minus_WarpX', 'fine_minus_WarpX')}
    report = dict(status='P55FE_PLATE_FINE_FREE_COMPARISON_MEASURED', case_id=cfg['case_id'],
                  recorded_steps=STEPS, particle_count_per_species=sum(COUNTS), method_order=list(METHODS),
                  species_order=list(SPECIES), signed_residual='JefiPIC candidate minus archived WarpX',
                  physical_scope='Each method advances its own original FREE initial particles. The field differences include trajectory and field-solver effects.',
                  frozen_lobe_particle_counts_per_species=list(COUNTS), drive_end_s=drive_end,
                  far_samples=len(times), far_time_span_s=times[[0, -1]].tolist(), far_point_m=point.tolist(),
                  far_total_fields_SI=far_metrics, far_E_and_Ez_below_5_percent_vs_WarpX=far_gate,
                  B_is_diagnostic=True, near_samples=len(near_clock), near_points_m=near.tolist(),
                  near_total_fields_SI=near_metrics, total_particle_momentum_half_step=total,
                  lobe_comparison_clock='P55EZ integer steps 153–452.',
                  lobe_momentum_method='All three use the P55EZ centered five-position reconstruction at the same coarse time spacing. Whole-species comparisons use original native momentum on the common half-step clock.',
                  lobe_electric_dipole_definition='Net signed macro charge times displacement from the common initial position; C m.',
                  reconstructed_lobe_sums_vs_own_native_total=sum_checks,
                  fine_lobe_sum_minus_native_total_max_abs_kg_m_s=sum_residual.tolist(),
                  lobe_windows=groups, lobe_checkpoints=points)
    out = Path(out)
    trial = out / 'FREE_MATCHED.tmp.npz'
    np.savez_compressed(trial, method_names=np.array(METHODS), far_t_s=times, far_point_m=point, far_fields_SI=far,
                        near_t_s=near_clock, near_point_m=near, near_fields_SI=near_fields,
                        momentum_t_s=momentum_clock, momentum_kg_m_s=momentum,
                        lobe_t_s=source_clock, lobe_momentum_kg_m_s=lp, lobe_dipole_C_m=ld,
                        fine_native_lobe_momentum_kg_m_s=new_lobe_p)
    trial.replace(out / 'FREE_MATCHED.npz')
    trial = out / 'FREE_COMPARISON.tmp.json'
    trial.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    trial.replace(out / 'FREE_COMPARISON.json')
    return report
