"""Validate the prior D625 observation and report the independent repeat."""

from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ARCHIVE_SHA256 = 'eb52ee278abe3b930a65296943558ea76f8f88ff7a6611d8e38c50555c286c0b'
CASE_ID = 'P55BK_PAIRED_CLOUD_ALIGNED_PEC_CUBOID_V1:P55BO:D625'
SAMPLES = 164
WARPX_STEPS = 3062
G4_STEPS = 778
ARENA_BYTES = 8 * 2**30
CHANNELS = {'E': slice(0, 3), 'Ez': 2, 'B': slice(3, 6),
            'Ex': 0, 'Ey': 1, 'Bx': 3, 'By': 4, 'Bz': 5}
GATE = 0.05


def _digest(blob):
    return sha256(blob).hexdigest()


def _checks(condition, text):
    if not condition:
        raise ValueError(text)


def _metrics(candidate, reference):
    for item in (candidate, reference):
        _checks(item.shape == (SAMPLES, 1, 6) and np.isfinite(item).all(),
                'Expected exactly 164 aligned, finite single-probe six-component rows')
    result = {}
    for name, index in CHANNELS.items():
        error = candidate[..., index] - reference[..., index]
        ref = reference[..., index]
        norm = float(np.linalg.norm(ref))
        result[name] = dict(relative_L2=float(np.linalg.norm(error)) / norm if norm else None,
                            reference_RMS_SI=float(np.sqrt(np.mean(ref * ref))),
                            difference_RMS_SI=float(np.sqrt(np.mean(error * error))),
                            difference_max_abs_SI=float(np.max(np.abs(error))))
    return result


def _same_metrics(measured, recorded):
    return all(measured[k]['relative_L2'] is not None and
               abs(measured[k]['relative_L2'] - recorded[k]) < 2e-13 for k in CHANNELS)


def read_prior(path):
    """Return the audited P55ES D625 plan and waveform plus other archived rows."""
    path = Path(path)
    contents = path.read_bytes()
    _checks(_digest(contents) == ARCHIVE_SHA256, 'P55ES result ZIP hash differs')
    with ZipFile(BytesIO(contents)) as saved:
        names = saved.namelist()
        catalog = json.loads(saved.read('RESULT_CATALOG.json'))
        _checks(len(names) == len(set(names)) and set(names) == set(catalog) | {'RESULT_CATALOG.json'},
                'P55ES result catalog does not cover exactly the original ZIP members')
        for name, wanted in catalog.items():
            _checks(_digest(saved.read(name)) == wanted, f'P55ES member hash differs: {name}')

        def read(name):
            return json.loads(saved.read(name))

        scope = read('RUN_SCOPE.json')
        plan = read('DISTANCE_PLAN.json')
        geometry = plan['cases']['D625']
        rows = read('DISTANCE_EFFICIENCY.json')['rows']
        [row] = [candidate for candidate in rows if candidate['distance_mm'] == 625]
        seal = read('D625_WARPX/COMPLETE.json')
        g4_telemetry = read('G4_SHARED/G4_TELEMETRY.json')
        g4_seal = read('G4_SHARED/WORKER.json')
        case, times = geometry['case'], np.asarray(geometry['times_s'], dtype=np.float64)
        _checks(scope['execution_exit_code'] == 0 and 'D625' in scope['new_WarpX_completions'] and
                scope['new_G4_source_completions'] == 1 and g4_seal['quality']['passed'] is True,
                'P55ES lacks one of the original completed D625 branches')
        _checks(case['case_id'] == CASE_ID and case['warpx_grids'] == [[168, 168, 1504]] and
                case['steps'] == WARPX_STEPS and case['particles_per_species'] == 42168 and
                case['warpx_pml_cells'] == [28] and seal['case'] == case and seal['label'] == 'D625' and
                plan['source_steps'] == g4_seal['source_steps'] == G4_STEPS and
                plan['passive_receivers_per_task'] == 1 and seal['initial_arena_bytes'] == ARENA_BYTES,
                'P55ES D625 workload differs from the original geometry, grid or step count')
        _checks(times.shape == (SAMPLES,) and np.isfinite(times).all() and
                np.allclose(np.diff(times), case['dt_s'], rtol=0., atol=5e-21),
                'P55ES D625 observation window differs from the original 164-frame clock')
        warped = seal['telemetry']
        sampled_wx_uuid = warped['GPU_activity_check']['telemetry']['uuid']
        _checks(row['valid_full_window_timed_comparison'] is True and
                seal['count_audit'] == row['count_audit'] and
                g4_telemetry['overall']['status'] == 'NO_FOREIGN_GPU_ACTIVITY_SAMPLED' and
                g4_telemetry['overall']['monitoring_coverage_complete'] is True and
                warped['GPU_activity_check']['timing_gpu_clean'] is True and
                g4_telemetry['GPU']['uuid'] == sampled_wx_uuid and
                row['WarpX_seconds'] == warped['wall_s'] and
                row['G4_shared_worker_seconds'] == g4_telemetry['process_wall_s'] and
                abs(row['G4_seconds']-(row['G4_shared_worker_seconds']-row['G4_shared_replays_seconds']
                    + row['G4_receiver_replay_seconds'])) < 1e-12,
                'P55ES D625 timing, activity, or original count evidence differs')
        _checks(seal['observations_sha256'] == catalog['D625_WARPX/OBSERVABLES.npz'] and
                g4_seal['observations_sha256'] == catalog['G4_SHARED/OBSERVABLES.npz'],
                'The old completion markers do not seal the archived observations')
        with np.load(BytesIO(saved.read('D625_MATCHED_FIELDS.npz')), allow_pickle=False) as aligned:
            g4_fields = aligned['G4_total_SI']
            wx_fields = aligned['WarpX_total_SI']
            _checks(np.array_equal(aligned['time_s'], times) and
                    np.array_equal(aligned['point_m'], case['probes_m']) and
                    np.array_equal(aligned['count_preserving_frames'], np.ones(SAMPLES, dtype=bool)) and
                    _same_metrics(_metrics(g4_fields, wx_fields), row['full_164_relative_L2']),
                    'P55ES D625 waveform, point, time alignment or error summary differs')
        return dict(case=case, times=times, row=row, G4_fields=g4_fields, WarpX_fields=wx_fields,
                    raw_shared_G4_s=g4_telemetry['process_wall_s'],
                    WarpX_executable_sha256=seal['executable_sha256'],
                    archived_rows=[item for item in rows if item['distance_mm'] != 625],
                    common_emission_window_s=plan['common_emission_window_s'], archive_sha256=ARCHIVE_SHA256,
                    archived_gpu=g4_telemetry['GPU'],
                    archived_warpx_input_sha256=seal['input_sha256'],
                    archived_warpx_used_inputs_sha256=seal['used_inputs_sha256'])


def analyze_pair(case, times, prior, g4_wave, warp_wave, count, g4_runtime, wx_runtime):
    """Numerics and qualified timing remain separate even if either gate fails."""
    _checks(case == prior['case'] and np.array_equal(times, prior['times']),
            'New run does not use the original D625 plan and receive clock')
    measured = _metrics(g4_wave, warp_wave)
    electric_checks = {k: measured[k]['relative_L2'] is not None and measured[k]['relative_L2'] < GATE
                       for k in ('E', 'Ez')}
    electric_ok = all(electric_checks.values())
    expected = [case['particles_per_species']] * 2
    count_ok = bool(count.get('strict_particle_count_gate') == 'PASS'
                    and count.get('native_count_frames') == case['steps'] + 1
                    and count.get('pre_first_change_receive_frames') == SAMPLES
                    and count.get('min_per_species') == expected and count.get('finish_per_species') == expected)
    same_gpu = bool(g4_runtime['GPU'].get('uuid') and g4_runtime['GPU']['uuid'] == wx_runtime['GPU'].get('uuid')
                    and 'H100' in g4_runtime['GPU'].get('name', '') and 'H100' in wx_runtime['GPU'].get('name', ''))
    g4_s, wx_s = (float(record['process_wall_s']) for record in (g4_runtime, wx_runtime))
    _checks(all(isfinite(seconds) and seconds > 0. for seconds in (g4_s, wx_s)),
            'D625 timing receipt lacks a positive finite full process wall time')
    wx_native = wx_runtime.get('native_wall_s')
    if wx_native is not None:
        _checks(isfinite(wx_native) and 0. < wx_native <= wx_s,
                'WarpX native time lies outside its independent launcher interval')
    peaks_available = all(record.get('peak_sampled_GPU_GiB') is not None
                          and isfinite(record['peak_sampled_GPU_GiB'])
                          and record['peak_sampled_GPU_GiB'] > 0.
                          for record in (g4_runtime, wx_runtime))
    timing_checks = dict(same_physical_H100=same_gpu, G4_clean_GPU_sampling=g4_runtime['clean'] is True,
                         WarpX_clean_GPU_sampling=wx_runtime['clean'] is True,
                         both_sampled_process_peaks_available=peaks_available)
    qualified = electric_ok and count_ok and all(timing_checks.values())
    margin = wx_s - g4_s
    old = prior['row']
    old_norm_margin = old['WarpX_seconds'] - old['G4_seconds']
    old_raw_margin = old['WarpX_seconds'] - prior['raw_shared_G4_s']
    compared = dict(old_normalized_G4_single_probe_s=old['G4_seconds'],
                    old_raw_G4_shared_three_replays_s=prior['raw_shared_G4_s'],
                    old_WarpX_native_s=old['WarpX_seconds'],
                    old_normalized_margin_s=old_norm_margin, old_full_shared_G4_margin_s=old_raw_margin,
                    new_worker_margin_minus_old_normalized_margin_s=margin-old_norm_margin,
                    new_native_margin_minus_old_normalized_margin_s=(wx_native-g4_s-old_norm_margin
                                                                    if wx_native is not None else None),
                    prior_G4_timing_method=old['timing_G4_method'],
                    prior_WarpX_arena_configuration=old['WarpX_arena_configuration'],
                    prior_G4_sampled_peak_GiB=old['G4_peak_GiB'], prior_WarpX_sampled_peak_GiB=old['WarpX_peak_GiB'],
                    prior_E_relative_L2=old['E_relative_L2'], prior_Ez_relative_L2=old['Ez_relative_L2'],
                    prior_GPU=prior['archived_gpu'], archive_sha256=prior['archive_sha256'])
    return dict(status='D625_PAIR_MEASURED_QUALIFIED' if qualified else 'D625_PAIR_MEASURED_NOT_QUALIFIED',
                case_id=case['case_id'], distance_mm=625, frames=SAMPLES, receiver_point_m=case['probes_m'],
                receive_window_s=np.asarray(times)[[0, -1]].tolist(),
                common_emission_window_s=prior['common_emission_window_s'],
                G4_source_steps=G4_STEPS, WarpX_steps=WARPX_STEPS, WarpX_grid=case['warpx_grids'][0],
                WarpX_initial_arena_bytes=ARENA_BYTES, WarpX_executable_sha256=prior['WarpX_executable_sha256'],
                reference='Original 164-time, full-frequency WarpX PEC waveform for this new pair.',
                G4_vs_WarpX=measured, electric_threshold_relative_L2=GATE,
                electric_gate_checks=electric_checks, electric_gate_passed=electric_ok, magnetic_is_diagnostic=True,
                WarpX_particle_count=count, strict_particle_count_passed=count_ok,
                G4_vs_prior_G4=_metrics(g4_wave, prior['G4_fields']),
                WarpX_vs_prior_WarpX=_metrics(warp_wave, prior['WarpX_fields']), timing_checks=timing_checks,
                qualified_timing=qualified, speed_advantage_reproduced=qualified and margin > 0.,
                timing=dict(G4=g4_runtime, WarpX=wx_runtime, WarpX_minus_G4_s=margin,
                            WarpX_native_minus_G4_worker_s=wx_native-g4_s if wx_native is not None else None,
                            WarpX_over_G4_speed_ratio=wx_s/g4_s,
                            fractional_G4_time_saving=margin/wx_s,
                            scope='One measured standalone pair. Sampled peak process memory and GPU activity.'),
                P55ES_D625_context=compared,
                other_P55ES_distances_reused=prior['archived_rows'])
