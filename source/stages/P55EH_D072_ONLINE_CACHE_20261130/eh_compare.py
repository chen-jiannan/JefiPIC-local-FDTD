"""Verify and compare the cached D072 pair with the original P55EC online pair."""

import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np

from ec_report import CHANNELS, interpolate


BASELINE_NAME = 'P55EC_D072_ONLINE_G4_RESULTS.zip'
BASELINE_SHA256 = '6de219e108b4fceb7aa15c2d21ec20b31da7f5f35be8e284f98d6ab2cc5b1b6a'
BASELINE_DELIVERY_SHA256 = '98171543dc1b154a2f6959740adb789d46be39c40f92931272478c5f1b0ce90d'
WINDOW_SHA256 = '3e0f5e7e86a689dfe85f8d3d600958fee411b37e761e81bd0076977a4929eea2'
BRANCHES = ('PEC', 'FREE')
FIELD_KEYS = ('fields_SI', 'incident_SI', 'scattered_SI')
NEAR_KEYS = ('near_fields_SI', 'near_incident_SI', 'near_scattered_SI')
COMPONENTS = ('Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz')
SPECIES_AXES = tuple(f'{species}_{axis}' for species in ('electron', 'ion') for axis in 'xyz')
CHARGE_COLUMNS = ('old_total', 'new_total', 'incident', 'scattered_closed', 'scattered_volume',
                  'absolute_scattered_closed')
CHARGE_KEYS = ('surface_net_charge_C', 'surface_centered_pz_C_m', 'surface_integral_Kz_A_m')
TF4_KEYS = ('source_shape', 'dense_source_points', 'compact_source_points', 'exact_zero_interior_points',
            'all_published_rows_verified_zero_interior', 'source_index_sha256', 'fine_history_slots',
            'fine_ticks_written_including_initial', 'published_finalized_frames', 'last_finalized_fine_tick',
            'history_publication_timing_includes', 'device_mapper', 'mapper_plan_sha256', 'mapped_rows',
            'summary_scalars_per_publication', 'full_sigmaK_D2H_bytes', 'TF4_history_H2D_bytes',
            'scalar_D2H_bytes')
HALF_K_KEYS = ('kernel_sha256', 'even_half_steps', 'odd_half_steps', 'candidate_half_steps',
               'fallback_half_steps', 'surface_rows', 'surface_rows_by_face', 'gather_plan_sha256_i32_le',
               'normals_sha256_f64_le')
# Match the prior D072 P55CC/P55DI mixed equivalence tolerances.
RELATIVE_TOL = 5e-10
NORMALIZED_FIELD_ABS_TOL = 5e-13
MOMENTUM_ABS_TOL = 5e-29
CHARGE_ABS_TOL = 5e-23
DIPOLE_ABS_TOL = 5e-24
CURRENT_ABS_TOL = 5e-15


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_stream_shapes(raw, cfg, near, branch):
    from run_d072 import validate_near, validate_reference

    steps = cfg['steps']
    validate_reference(raw, cfg['particles_per_species'], steps+1, steps,
                       np.asarray(cfg['probes_m']), cfg['dt_s'])
    validate_near(raw, near, cfg['dt_s'])
    np.testing.assert_array_equal(raw['steps'], np.arange(steps+1))
    shapes = {**dict.fromkeys(FIELD_KEYS, (steps+1, len(cfg['probes_m']), 6)),
              'live_CIC_nodes': (steps,), 'max_scatter_push_norm': (steps,)}
    if branch == 'PEC':
        np.testing.assert_array_equal(raw['surface_net_charge_columns'], CHARGE_COLUMNS)
        shapes.update(surface_net_charge_C=(steps,6), surface_centered_pz_C_m=(steps,2),
                      surface_integral_Kz_A_m=(steps,), surface_transfer_gate_ratio=(steps,),
                      mapper_defects=(steps,3))
    for key, shape in shapes.items():
        if raw[key].shape != shape or not np.isfinite(raw[key]).all():
            raise ValueError(f'Invalid D072 {branch} data shape or value: {key}')


def load_baseline(evidence_dir, cfg, window, near):
    """Authenticate the untouched P55EC result ZIP and both branch seals."""
    from run_d072 import EvidenceError

    path = evidence_dir/BASELINE_NAME
    if not path.is_file():
        raise EvidenceError(f'Missing original P55EC archive: {path}')
    archive_bytes = path.read_bytes()
    if digest(archive_bytes) != BASELINE_SHA256:
        raise EvidenceError(f'Original P55EC result SHA256 differs: {path}')
    raw, seals, verified = {}, {}, {}
    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        identity = json.loads(archive.read('IDENTITY.json'))
        scope = json.loads(archive.read('RUN_SCOPE.json'))
        baseline_report = json.loads(archive.read('D072_ONLINE_G4_REPORT.json'))
        if (archive.testzip() is not None or scope['execution_exit_code'] != 0
                or scope['status'] != 'P55EC_PAIR_COMPLETE_E_EZ_TARGET_MET'
                or identity['delivery_sha256'] != BASELINE_DELIVERY_SHA256
                or identity['operator'] != 'V032+NATURAL_HALF_STEP+UNIFIED_G4'
                or identity['surface'] != 'P55DI_SINGLE_CLOSED_YEE+ORIGINAL_K_MAPPER_TF4'
                or identity['coarse_steps'] != cfg['steps'] or cfg['steps'] != 778
                or any(identity[key] != cfg[key] for key in ('case_id', 'case_sha256', 'particle_sha256'))
                or baseline_report['original_164_frames'] != 164 or len(window) != 164
                or digest(np.asarray(window, dtype='<f8').tobytes()) != WINDOW_SHA256
                or not np.allclose(window[[0,-1]], np.asarray(baseline_report['original_window_ps'])*1e-12,
                                   rtol=0., atol=2e-21)):
            raise EvidenceError('Original P55EC status, case, solver or remote clock mismatch')
        for branch in BRANCHES:
            seal_bytes = archive.read(f'{branch}/COMPLETE.json')
            observations = archive.read(f'{branch}/OBSERVABLES.npz')
            seal = json.loads(seal_bytes)
            if (seal['status'] != 'D072_ONLINE_BRANCH_COMPLETE' or seal['branch'] != branch
                    or seal['identity'] != identity or seal['observations_sha256'] != digest(observations)):
                raise EvidenceError(f'Original P55EC {branch} completion seal differs')
            with np.load(io.BytesIO(observations), allow_pickle=False) as data:
                raw[branch] = dict(data)
            check_stream_shapes(raw[branch], cfg, near, branch)
            quality = branch_quality(raw[branch], seal, cfg, branch, seal)
            if not quality['pass']:
                raise EvidenceError(f'Invalid frozen P55EC {branch} branch: {quality["checks"]}')
            seals[branch] = seal
            verified[branch] = dict(seal_sha256=digest(seal_bytes), observations_sha256=digest(observations))
    return raw, seals, dict(archive_file=BASELINE_NAME, archive_sha256=BASELINE_SHA256,
                            delivery_sha256=BASELINE_DELIVERY_SHA256, source_exit_code=0,
                            original_identity=identity, branches=verified)


def relative_l2(new, old):
    scale = np.linalg.norm(old)
    return float(np.linalg.norm(new-old)/scale) if scale else None


def parity(new, old, floor, labels):
    if new.shape != old.shape or not np.isfinite(new).all() or not np.isfinite(old).all():
        raise ValueError('Invalid sampled array in closed-loop parity')
    new, old = (a.reshape(-1, len(labels)) for a in (new, old))
    abs_delta = np.abs(new-old)
    floors = np.broadcast_to(floor, len(labels))
    ratio = abs_delta/(floors+RELATIVE_TOL*np.abs(old))
    return dict(pass_=bool(np.max(ratio) <= 1.), maximum_mixed_ratio=float(np.max(ratio)),
                sample_rows=len(old), components={
        name: dict(max_abs_error=float(abs_delta[:,i].max()), maximum_mixed_ratio=float(ratio[:,i].max()),
                   relative_L2=relative_l2(new[:,i], old[:,i]), absolute_floor=float(floors[i]),
                   reference_peak_abs=float(np.max(np.abs(old[:,i]))))
        for i,name in enumerate(labels)})


def field_parity(new, old, floors):
    report = parity(new, old, floors, COMPONENTS)
    report['vector_relative_L2'] = {name: relative_l2(new[..., k], old[..., k])
                                    for name,k in CHANNELS.items() if name in ('E','B')}
    return report


def branch_quality(raw, seal, cfg, branch, baseline):
    steps, factor = cfg['steps'], cfg['timefactor']
    continuity = seal['continuity']
    peaks = raw['max_scatter_push_norm']
    feedback = np.flatnonzero(peaks > 0.)
    first = int(feedback[0]) if len(feedback) else None
    checks = dict(
        all_original_V032_intervals=(
            continuity['samples'] == steps*factor == 3112
            and continuity['exact_CIC_face_continuity_pass'] is True
            and continuity['rho_history_roundoff_consistency_pass'] is True
            and 0. <= continuity['worst_mixed_gate_ratio'] <= 1.
            and 0. <= continuity['worst_history_defect_rel_to_deposition_rate'] <= 1e-10
            and seal['history_last_committed_tick'] == steps*factor),
        original_source_guard_and_subluminal_speed=(
            seal['min_source_margin_norm'] > cfg['jefi_source_h_norm']
            and 0. <= seal['max_particle_speed_over_c'] < 1.),
        causal_incident_and_original_delayed_p3=(
            seal['far_and_PIC_no_uncommitted_rows'] is True and seal['passive_p3_clock_buffer_coarse_steps']==1
            and seal['passive_p3_column']==baseline['passive_p3_column']==5323),
        active_CIC_support=bool(np.all((raw['live_CIC_nodes'] > 0) & (raw['live_CIC_nodes'] <= 8000))),
        original_advance_counts=(seal['local_updates'], seal['surface_frames'])
                                == ((2*steps+1,steps) if branch=='PEC' else (0,0)),
        physical_feedback=(len(feedback)>0) == (branch=='PEC') and bool(np.all(peaks >= 0.))
                          and first == seal['first_nonzero_feedback_step_zero_based']
                          and len(feedback) == seal['nonzero_feedback_boris_steps'],
    )
    if branch == 'PEC':
        flux, sigma, tf4, half_k = (seal[name] for name in ('flux','sigma','TF4','half_K'))
        transfer = raw['surface_transfer_gate_ratio']
        defects = raw['mapper_defects']
        checks.update(
            unchanged_local_geometry_and_boundary=(
                seal['local_geometry'] == baseline['local_geometry'] and seal['max_boundary_residual'] == 0.),
            closed_Yee_flux_and_transfer=(
                sigma['operator'] == baseline['sigma']['operator'] and sigma['audit'] == flux
                and flux['pass_flux_gates'] is True and flux['frames_checked'] == steps
                and 0. <= flux['max_telescope_gate_ratio'] <= 1. and 0. <= flux['max_transfer_gate_ratio'] <= 1.
                and sigma['fused_publications'] == steps and sigma['fallback_publications'] == 0
                and bool(np.all((transfer >= 0.) & (transfer <= 1.)))),
            original_half_K=(
                all(half_k[k] == baseline['half_K'][k] for k in HALF_K_KEYS)
                and half_k['even_half_steps'] == half_k['odd_half_steps'] == steps
                and half_k['candidate_half_steps'] == 2*steps and half_k['fallback_half_steps'] == 0),
            original_mapper_and_TF4=(
                all(tf4[k] == baseline['TF4'][k] for k in TF4_KEYS)
                and tf4['published_finalized_frames'] == steps and tf4['mapped_rows'] == 9702
                and tf4['fine_ticks_written_including_initial'] == factor*steps+1
                and tf4['last_finalized_fine_tick'] == factor*(steps-1)
                and bool(np.all((defects >= 0.) & (defects <= 64*np.finfo(np.float64).eps)))),
        )
    else:
        checks['FREE_scattered_fields_zero'] = not bool(np.any(raw['scattered_SI'])
                                                      or np.any(raw['near_scattered_SI']))
    return {'pass': all(checks.values()), 'checks': checks, 'continuity': continuity,
            'first_nonzero_feedback_step_zero_based': first, 'nonzero_feedback_steps': len(feedback),
            'local_updates': seal['local_updates'], 'surface_frames': seal['surface_frames'],
            'flux': seal.get('flux')}


def compare_surface(new, old):
    charge, pz, kz = CHARGE_KEYS
    reports = {
        charge: parity(new[charge], old[charge], CHARGE_ABS_TOL, CHARGE_COLUMNS),
        pz: parity(new[pz], old[pz], DIPOLE_ABS_TOL, ('legacy', 'closed_Yee')),
        kz: parity(new[kz], old[kz], CURRENT_ABS_TOL, ('Kz',)),
    }
    return dict(pass_=all(x['pass_'] for x in reports.values()), metrics=reports,
                frames=len(old[kz]), local_surface_pointwise_comparison='UNAVAILABLE_FROM_P55EC_ARCHIVE',
                scope='Full saved histories of the net/integrated sigma and axial K summaries, plus original flux, half-K and mapper/TF4 gates.',
                max_surface_transfer_gate_ratio=dict(P55EC=float(old['surface_transfer_gate_ratio'].max()),
                                                     cached=float(new['surface_transfer_gate_ratio'].max())),
                max_mapper_defects=dict(P55EC=old['mapper_defects'].max(axis=0).tolist(),
                                        cached=new['mapper_defects'].max(axis=0).tolist()))


def compare_timing(old, new):
    phase_keys = ('setup_wall_s', 'loop_wall_s', 'write_wall_s', 'worker_wall_seconds')
    candidate_phases = ('input_verification_wall_s', 'cuda_context_wall_s', 'cache_setup_wall_s',
                        'prefix_loop_wall_s', 'steady_loop_wall_s', 'steady_phase_wall_s', 'process_wall_s')
    same_gpu = old['GPU']['uuid'] == new['GPU']['uuid']
    phases = {}
    for key in phase_keys:
        before, after = old[key], new[key]
        phases[key] = dict(P55EC_s=before, cached_s=after, measured_difference_s=before-after,
                           archived_over_new_ratio=before/after if after > 0. else None)
    return dict(same_GPU_UUID=same_gpu, P55EC_GPU=old['GPU'], cached_GPU=new['GPU'],
                paired_timing_certified=False, phases=phases, P55EC_activity_telemetry='NOT_ARCHIVED',
                cached_GPU_activity=new.get('GPU_activity'),
                cached_GPU_activity_by_phase=new.get('GPU_activity_by_phase'),
                archived_timing_grade='SAME_GPU_ARCHIVE_COMPARISON' if same_gpu else 'DIFFERENT_GPU_ARCHIVE_COMPARISON',
                P55EC_sampled_memory=old.get('GPU_monitor'), cached_sampled_memory=new.get('GPU_monitor'),
                cached_breakdown={k:new[k] for k in candidate_phases if k in new},
                cache_online=new.get('cache_online'),
                scope='Archive-to-new wall times, not a jointly monitored paired timing or a WarpX speed comparison.')


def make_report(cfg, window, near, baseline_raw, baseline_seals, cached_raw, cached_seals):
    """Return closed-loop equivalence and timing on the original D072 clocks."""
    from case_contract import C

    abs_field = NORMALIZED_FIELD_ABS_TOL*cfg['field_scale_V_m']
    floors = np.asarray([abs_field]*3+[abs_field/C]*3)
    result, audit = {}, {}
    for branch in BRANCHES:
        old, new = baseline_raw[branch], cached_raw[branch]
        base, seal = baseline_seals[branch], cached_seals[branch]
        check_stream_shapes(new, cfg, near, branch)
        audit[branch] = branch_quality(new, seal, cfg, branch, base)
        aligned_old, aligned_new = ({key:interpolate(a['field_t_s'],a[key],window)
                                    for key in FIELD_KEYS} for a in (old,new))
        parity_fields = dict(
            native={key:field_parity(new[key], old[key], floors) for key in FIELD_KEYS},
            far_164={key:field_parity(aligned_new[key], aligned_old[key], floors) for key in FIELD_KEYS},
            near={key:field_parity(new[key], old[key], floors) for key in NEAR_KEYS},
        )
        momentum = parity(new['momentum_kg_m_s'],old['momentum_kg_m_s'],
                          MOMENTUM_ABS_TOL,SPECIES_AXES)
        peaks = parity(new['max_scatter_push_norm'],old['max_scatter_push_norm'],
                       NORMALIZED_FIELD_ABS_TOL,('normalized_feedback_peak',))
        result[branch] = dict(physical_audit_pass=audit[branch]['pass'],
            parity_fields=parity_fields, species_total_momentum_kg_m_s=momentum,
            max_scatter_push_norm=peaks,
            changed_CIC_count_steps=int(np.count_nonzero(new['live_CIC_nodes'] != old['live_CIC_nodes'])),
            feedback_nonzero_mask_equal=bool(np.array_equal(new['max_scatter_push_norm'] > 0.,
                                                           old['max_scatter_push_norm'] > 0.)),
            timing=compare_timing(base,seal))

    surface = compare_surface(cached_raw['PEC'], baseline_raw['PEC'])
    delta_momenta = [d['PEC']['momentum_kg_m_s']-d['FREE']['momentum_kg_m_s']
                     for d in (baseline_raw,cached_raw)]
    old_first = baseline_seals['PEC']['first_nonzero_feedback_step_zero_based']
    new_first = audit['PEC']['first_nonzero_feedback_step_zero_based']
    first = None if new_first is None else max(old_first,new_first)
    delta = None if first is None else parity(delta_momenta[1][first:], delta_momenta[0][first:],
                                              2*MOMENTUM_ABS_TOL,SPECIES_AXES)
    if delta is not None:
        delta.update(first_common_push_zero_based=first, first_common_momentum_time_ps=float(
                         cached_raw['PEC']['momentum_t_s'][first]*1e12),
                     P55EC_peak_by_species_xyz=np.max(np.abs(delta_momenta[0][first:]),axis=0).tolist(),
                     cached_peak_by_species_xyz=np.max(np.abs(delta_momenta[1][first:]),axis=0).tolist())

    def aligned_delta(pair):
        p,f = (pair[b] for b in BRANCHES)
        return (interpolate(p['field_t_s'],p['fields_SI'],window)
                - interpolate(f['field_t_s'],f['fields_SI'],window))

    far_delta = field_parity(aligned_delta(cached_raw),aligned_delta(baseline_raw),2*floors)
    checks = dict(
        complete_V032_and_FDTD_TF4_surface_gates=all(audit[b]['pass'] for b in BRANCHES),
        same_feedback_onset_and_mask=all(result[b]['feedback_nonzero_mask_equal'] for b in BRANCHES),
        full_surface_archived_compact_histories=surface['pass_'],
        branch_species_momentum_and_feedback=all(result[b][name]['pass_'] for b in BRANCHES
                                                 for name in ('species_total_momentum_kg_m_s','max_scatter_push_norm')),
        post_feedback_species_PEC_minus_FREE_momentum=bool(delta is not None and delta['pass_']),
        native_far_and_near_six_components=all(entry['pass_'] for b in BRANCHES for group in ('native','near')
                for entry in result[b]['parity_fields'][group].values()),
        original_164_far_six_components=all(entry['pass_'] for b in BRANCHES
                for entry in result[b]['parity_fields']['far_164'].values()),
        original_164_PEC_minus_FREE_six_components=far_delta['pass_'],
    )
    passed = all(checks.values())
    return dict(status='P55EH_ONLINE_PARITY_PASS' if passed else 'P55EH_ONLINE_PARITY_FAIL',
                all_pass=passed, checks=checks, case_id=cfg['case_id'], V032_and_surface_quality=audit,
                original_164_frames=len(window), original_164_window_s=window[[0,-1]].tolist(),
                original_window_f64_little_endian_SHA256=WINDOW_SHA256,
                point_m=cached_raw['PEC']['point_m'].tolist(), momentum_scope='Totals of all particles per species',
                branches=result, surface=surface, post_feedback_PEC_minus_FREE_momentum=delta,
                far_164_total_PEC_minus_FREE=far_delta,
                parity_tolerance={'relative': RELATIVE_TOL, 'field_absolute_normalized': NORMALIZED_FIELD_ABS_TOL,
                                  'sum_rule': 'Difference between PEC and FREE uses the summed absolute floors.',
                                  'rule': 'Pointwise abs(candidate-reference) <= absolute_floor + relative*abs(reference).'},
                new_WarpX_runs=0), passed
