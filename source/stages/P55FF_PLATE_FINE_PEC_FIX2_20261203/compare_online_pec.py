"""Compare the original and refined thin-plate PEC/FREE pairs on frozen clocks."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


METHODS = ('JefiPIC_20', 'JefiPIC_60', 'WarpX_168')
SPECIES = ('electrons', 'ions')
XYZ = ('x', 'y', 'z')


def load_original_comparison(directory):
    path = Path(directory) / 'plate_data.py'
    spec = spec_from_file_location('p55et_cpu_plate_data', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paired_metrics(plate, values):
    coarse, fine, warp = values
    old = plate._metrics(coarse, warp)
    new = plate._metrics(fine, warp)
    change = plate._metrics(fine, coarse)
    old.update(signed_mean_difference=np.asarray(np.mean(coarse-warp, axis=0)).tolist())
    new.update(signed_mean_difference=np.asarray(np.mean(fine-warp, axis=0)).tolist())
    change.update(signed_mean_difference=np.asarray(np.mean(fine-coarse, axis=0)).tolist())
    rel_drop = old['relative_L2'] - new['relative_L2'] if old['relative_L2'] is not None else None
    old_rms = old['absolute_RMS']
    return dict(coarse_minus_WarpX=old, fine_minus_WarpX=new, fine_minus_coarse=change,
                relative_L2_drop_percentage_points=100.*rel_drop if rel_drop is not None else None,
                absolute_RMS_drop_fraction=1.-new['absolute_RMS']/old_rms if old_rms else None)


def field_metrics(plate, waveforms):
    return {component: paired_metrics(plate, waveforms[..., ids]) for component, ids in plate.CHANNELS.items()}


def particle_metrics(plate, momentum):
    return {'xyz': paired_metrics(plate, momentum),
            **{axis: paired_metrics(plate, momentum[..., i]) for i, axis in enumerate(XYZ)}}


def native_fine_free_valid(plate, cfg, near, times, bank):
    if len(bank['field_t_s']) == plate.STEPS+1:
        plate.validate_observations(cfg, near, bank, 'G4')
        return
    # P55FE already saved 164 aligned far samples and full near and momentum clocks.
    n, dt = plate.STEPS, cfg['dt_s']
    np.testing.assert_array_equal(bank['field_t_s'], times)
    np.testing.assert_allclose(bank['point_m'], cfg['probes_m'], rtol=0., atol=2e-15)
    np.testing.assert_allclose(bank['near_point_m'], near, rtol=0., atol=2e-15)
    np.testing.assert_allclose(bank['near_t_s'], np.arange(n)*dt, rtol=0., atol=3e-24)
    np.testing.assert_allclose(bank['momentum_t_s'], (np.arange(n)+.5)*dt, rtol=0., atol=3e-24)
    shapes = {'fields_SI': (len(times), 1, 6), 'near_fields_SI': (n, 3, 6),
              'momentum_kg_m_s': (n, 2, 3)}
    for key, shape in shapes.items():
        if bank[key].shape != shape or not np.isfinite(bank[key]).all():
            raise ValueError(f'Invalid archived P55FE comparison field {key}')


def verify_feedback(pec, receipt, steps):
    feedback = pec['max_scatter_push_norm']
    if feedback.shape != (steps,) or not np.isfinite(feedback).all() or np.any(feedback < 0.):
        raise ValueError('Invalid recorded PEC force-feedback norm')
    active = np.flatnonzero(feedback)
    first = receipt['first_nonzero_feedback_step_zero_based']
    if (not len(active) or not 0 < first < steps or active[0] != first
            or len(active) != receipt['nonzero_feedback_boris_steps']):
        raise ValueError('Fine PEC feedback record differs from actual scattered field applied to the push')
    return int(first), int(len(active))


def field_series(plate, pec, free, near_clock, far_clock, engine):
    far = np.stack([plate._interp(bank['field_t_s'], bank['fields_SI'][:, :1], far_clock)
                    for bank in (pec, free)])
    if engine == 'WarpX':
        near = np.stack([plate._interp(bank['field_t_s'], bank['fields_SI'][:, 1:], near_clock)
                         for bank in (pec, free)])
    else:
        near = np.stack([bank['near_fields_SI'] for bank in (pec, free)])
    return far, near


def far_increment_terms(plate, times, pec, free_far, increment):
    clock = pec['field_t_s']
    incident = plate._interp(clock, pec['incident_SI'], times) - free_far
    scattered = plate._interp(clock, pec['scattered_SI'], times)
    fields = {}
    for component, ids in plate.CHANNELS.items():
        a, b, combined = incident[..., ids], scattered[..., ids], increment[..., ids]
        fields[component] = dict(
            incident_PEC_minus_FREE_RMS_SI=float(np.sqrt(np.mean(a**2))),
            explicit_surface_scattered_RMS_SI=float(np.sqrt(np.mean(b**2))),
            combined_PEC_minus_FREE_RMS_SI=float(np.sqrt(np.mean(combined**2))),
            signed_cross_mean_SI_squared=float(2.*np.mean(a*b)),
            reconstruction_max_abs_SI=float(np.max(np.abs(a+b-combined))))
    return fields, incident, scattered


def fine_lobe_diagnostics(plate, pec, free, first, lobe_counts):
    # WarpX PEC stores native sums per species. The two-lobe delta is measured only
    # between the two fine JefiPIC branches where both original cohorts are tracked.
    output, arrays = dict(scope='Fine JefiPIC PEC minus fine FREE on the same initial lobe labels.'), {}
    momentum_key = 'lobe_momentum_kg_m_s'
    if momentum_key in pec and momentum_key in free:
        native = pec[momentum_key]
        flat = free[momentum_key]
        shape = (plate.STEPS, len(lobe_counts), len(SPECIES), len(XYZ))
        if (native.shape != shape or flat.shape != shape or not np.isfinite(native).all()
                or not np.isfinite(flat).all()):
            raise ValueError('Fine lobe momentum is not a paired full-clock record')
        for bank, part in ((pec, native), (free, flat)):
            np.testing.assert_allclose(np.sum(part, axis=1), bank['momentum_kg_m_s'],
                                       rtol=1.e-12, atol=1.e-29)
        delta = native-flat
        arrays['fine_lobe_momentum_delta_kg_m_s'] = delta
        after = delta[first:]
        output.update(momentum_samples=len(delta), momentum_after_feedback={
            f'lobe_{i}': {s: {
                'rms_xyz_kg_m_s': np.sqrt(np.mean(after[:, i, j]**2, axis=0)).tolist(),
                'signed_mean_xyz_kg_m_s': np.mean(after[:, i, j], axis=0).tolist(),
                'peak_abs_xyz_kg_m_s': np.max(np.abs(after[:, i, j]), axis=0).tolist(),
            } for j, s in enumerate(SPECIES)} for i in range(len(lobe_counts))})
    dipole_key = 'lobe_dipole_C_m'
    if dipole_key in pec and dipole_key in free:
        t_native = pec['field_t_s']
        t_free = free.get('lobe_dipole_t_s', free['field_t_s'])
        rows = (t_native >= t_free[0]) & (t_native <= t_free[-1])
        t = t_native[rows]
        if (pec[dipole_key].shape != (len(t_native), len(lobe_counts), 3)
                or free[dipole_key].shape != (len(t_free), len(lobe_counts), 3)
                or not np.isfinite(pec[dipole_key]).all()):
            raise ValueError('Fine lobe dipoles have an inconsistent position clock')
        dipole = pec[dipole_key][rows] - plate._interp(t_free, free[dipole_key], t)
        arrays['fine_lobe_dipole_t_s'] = t
        arrays['fine_lobe_dipole_delta_C_m'] = dipole
        use = t >= pec['momentum_t_s'][first]
        output.update(dipole_samples=len(t), dipole_after_feedback_samples=int(use.sum()),
                      dipole_span_s=t[[0, -1]].tolist())
        if np.any(use):
            chosen = dipole[use]
            output.update(dipole_after_feedback_signed_mean_xyz_C_m=np.mean(chosen, axis=0).tolist(),
                          dipole_after_feedback_rms_xyz_C_m=np.sqrt(np.mean(chosen**2, axis=0)).tolist())
    return output, arrays


def compare_online_pec(data, fine_pec_path, audit, out):
    """Write one compact waveform bank and the cross-solver PEC comparison report."""
    plate = load_original_comparison(data['plate_dir'])
    cfg, times, near = data['cfg'], np.asarray(data['times']), np.asarray(data['near'])
    references = data['reference']
    coarse_p, coarse_f, warp_p, warp_f = (
        references[key]['observables'] for key in ('G4_PEC', 'G4_FREE', 'WARPX_PEC', 'WARPX_FREE'))
    fine_f = data['fine_free_observables']
    with np.load(fine_pec_path, allow_pickle=False) as file:
        fine_p = dict(file)
    plate.validate_observations(cfg, near, fine_p, 'G4')
    native_fine_free_valid(plate, cfg, near, times, fine_f)
    if times.shape != (164,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0.):
        raise ValueError('The original 164-sample PEC comparison window is missing')
    native_receipt = references['G4_PEC']['receipt']['method']
    coarse_first, coarse_active = verify_feedback(coarse_p, native_receipt, plate.STEPS)
    fine_first, fine_active = verify_feedback(fine_p, audit, plate.STEPS)
    post_start = max(coarse_first, fine_first)
    tn, tm = fine_p['near_t_s'], fine_p['momentum_t_s']
    branches = ((coarse_p, coarse_f), (fine_p, fine_f), (warp_p, warp_f))
    waveforms = [field_series(plate, pec, free, tn, times, engine)
                 for (pec, free), engine in zip(branches, ('JefiPIC','JefiPIC','WarpX'))]
    far = np.stack([item[0] for item in waveforms])
    near_waves = np.stack([item[1] for item in waveforms])
    d_far, d_near = far[:, 0]-far[:, 1], near_waves[:, 0]-near_waves[:, 1]
    results_p = field_metrics(plate, far[:, 0])
    results_f = field_metrics(plate, far[:, 1])
    results_delta = field_metrics(plate, d_far)
    fine_terms, fine_inc_delta, fine_scat = far_increment_terms(plate, times, fine_p, far[1, 1], d_far[1])
    coarse_terms, coarse_inc_delta, coarse_scat = far_increment_terms(plate, times, coarse_p, far[0, 1], d_far[0])
    gates = {
        label: {k: (results_p[k][arm]['relative_L2'] is not None and results_p[k][arm]['relative_L2'] < .05)
                for k in ('E', 'Ez')}
        for label, arm in zip(METHODS[:2], ('coarse_minus_WarpX', 'fine_minus_WarpX'))}
    reference_delta_to_total_rms = {}
    for key in ('E', 'Ez', 'B'):
        total = results_p[key]['fine_minus_WarpX']['reference_RMS']
        delta = results_delta[key]['fine_minus_WarpX']['reference_RMS']
        reference_delta_to_total_rms[key] = delta/total if total else None
    near_reports = {
        f'probe_{i+1}': dict(total_PEC=field_metrics(plate, near_waves[:, 0, :, i]),
                            PEC_minus_FREE=field_metrics(plate, d_near[:, :, i]))
        for i in range(len(near))}
    p = np.stack([[plate._interp(b['momentum_t_s'], b['momentum_kg_m_s'], tm) for b in pair]
                  for pair in branches])
    d_p = p[:, 0] - p[:, 1]
    momentum = {s: particle_metrics(plate, d_p[:, post_start:, i]) for i, s in enumerate(SPECIES)}
    lobe_counts = np.bincount(data['lobe_ids'])
    if 'lobe_particle_counts_per_species' in fine_p:
        np.testing.assert_array_equal(fine_p['lobe_particle_counts_per_species'], lobe_counts)
    lobe_report, lobe_arrays = fine_lobe_diagnostics(plate, fine_p, fine_f, fine_first, lobe_counts)
    report = dict(status='P55FF_PLATE_FINE_PEC_COMPARISON_MEASURED', case_id=cfg['case_id'],
                  method_order=list(METHODS), steps=plate.STEPS, particles_per_species=cfg['particles_per_species'],
                  scope='Independent PEC and FREE branches with the same original initial particles, geometry and drive.',
                  fields_component_order=['Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz'],
                  far_samples=len(times), far_t_span_s=times[[0, -1]].tolist(),
                  far_point_m=cfg['probes_m'], far_PEC_total_SI=results_p, far_FREE_total_SI=results_f,
                  far_PEC_minus_FREE_SI=results_delta, far_PEC_total_E_and_Ez_below_5_percent_vs_WarpX=gates,
                  far_JefiPIC_increment_terms_SI=dict(JefiPIC_20=coarse_terms, JefiPIC_60=fine_terms),
                  fine_far_PEC_total_electric_gate_pass=all(gates[METHODS[1]].values()),
                  WarpX_delta_RMS_over_WarpX_total_PEC_RMS=reference_delta_to_total_rms,
                  magnetic_comparisons_are_diagnostic=True, near_points_m=near.tolist(),
                  near_samples=len(tn), near_span_s=tn[[0, -1]].tolist(), near_comparison_SI=near_reports,
                  post_feedback_momentum_clock_scope='Common JefiPIC half-step window after both JefiPIC arms have begun applying nonzero scattered feedback.',
                  first_nonzero_feedback_step_zero_based=dict(JefiPIC_20=coarse_first, JefiPIC_60=fine_first),
                  first_nonzero_feedback_push_momentum_t_s=dict(JefiPIC_20=float(tm[coarse_first]),
                                                                JefiPIC_60=float(tm[fine_first])),
                  nonzero_feedback_boris_steps=dict(JefiPIC_20=coarse_active, JefiPIC_60=fine_active),
                  post_feedback_momentum_samples=len(tm)-post_start,
                  post_feedback_momentum_span_s=tm[[post_start, -1]].tolist(),
                  pre_own_feedback_PEC_minus_FREE_peak_kg_m_s={
                      tag: float(np.max(np.abs(d_p[i, :first])))
                      for i, (tag, first) in enumerate(zip(METHODS[:2], (coarse_first, fine_first)))},
                  post_feedback_PEC_minus_FREE_momentum_kg_m_s=momentum,
                  fine_lobe_feedback=lobe_report)
    out = Path(out)
    tmp = out/'PEC_MATCHED.tmp.npz'
    np.savez_compressed(tmp, method_names=np.array(METHODS), branch_names=np.array(['PEC', 'FREE']),
                        far_t_s=times, far_point_m=cfg['probes_m'], far_fields_SI=far,
                        far_PEC_minus_FREE_SI=d_far, near_t_s=tn, near_point_m=near,
                        far_JefiPIC_incident_PEC_minus_FREE_SI=np.stack((coarse_inc_delta, fine_inc_delta)),
                        far_JefiPIC_explicit_scattered_SI=np.stack((coarse_scat, fine_scat)),
                        near_fields_SI=near_waves, near_PEC_minus_FREE_SI=d_near,
                        momentum_t_s=tm, momentum_kg_m_s=p, momentum_PEC_minus_FREE_kg_m_s=d_p, **lobe_arrays)
    tmp.replace(out/'PEC_MATCHED.npz')
    tmp = out/'PEC_COMPARISON.tmp.json'
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(out/'PEC_COMPARISON.json')
    return report
