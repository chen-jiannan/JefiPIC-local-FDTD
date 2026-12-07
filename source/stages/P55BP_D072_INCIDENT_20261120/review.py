"""The archived D072 clock, replay parity and same-track incident metrics."""

import json

import numpy as np

from case_contract import HERE, sha
from measure import CHANNELS, compare, sample
from study import study_plan


PARITY = 2e-5  # P55BL's inherited relative L2 numerical reproduction limit.
EVIDENCE = HERE / 'evidence'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def contract():
    plan, positions = study_plan()
    cfg = plan['branches']['D072']
    archived = read_json(EVIDENCE / 'PHYSICAL_PLAN.json')
    window = np.array(archived['sample_times_s']['D072'])
    np.testing.assert_allclose(window, plan['sample_times_s']['D072'], rtol=0, atol=5e-21)
    assert window.shape == (164,)
    assert archived['branches']['D072'] == cfg

    seal = read_json(EVIDENCE / 'JEFI_D072_COMPLETE.json')
    if (seal['case_id'] != cfg['case_id'] or seal['steps'] != cfg['steps']
            or seal['smoke_only'] or seal['particle_sha256'] != cfg['particle_sha256']):
        raise ValueError('Invalid P55BO D072 archived run identity')
    path = EVIDENCE / 'JEFI_D072_OBSERVABLES.npz'
    if sha(path) != seal['observations_sha256']:
        raise ValueError('P55BO D072 archived observations have changed')
    with np.load(path, allow_pickle=False) as data:
        obs = {k: data[k] for k in ('field_t_s', 'point_m', 'counts', 'fields_SI', 'incident_SI', 'scattered_SI')}
    np.testing.assert_allclose(obs['incident_SI'] + obs['scattered_SI'], obs['fields_SI'], rtol=1e-13, atol=1e-14)
    ref, clock = sample({**obs, 'fields_SI': obs['incident_SI']}, cfg, window, cfg['dt_s'])
    first, last = clock['enclosing_native_steps']
    native_frames = np.arange(first, last + 1, dtype=np.int64)
    return cfg, positions, window, native_frames, ref, clock


def replay_to_window(fields, native_frames, window, dt):
    clock = native_frames * dt
    if (fields.shape != (len(clock), 1, 6) or not np.isfinite(fields).all()
            or clock[0] > window[0] or clock[-1] < window[-1]):
        raise ValueError('GPU replay failed shape, finite-field or interpolation coverage check')
    result = np.stack([np.interp(window, clock, fields[:, 0, i]) for i in range(6)], axis=1)
    return result[:, None, :]


def parity(replay, archived):
    dif = compare(replay, archived)
    ok = all(dif[name]['relative_L2'] is not None and dif[name]['relative_L2'] <= PARITY for name in ('E', 'B'))
    return dict(p55bo_scope='AGREES_WITH_P55BO_DIRECT_WAVEFORM' if ok else 'P55BL_SAME_GEOMETRY_PROXY_ONLY',
                transfer_check_met=ok, vector_E_and_B_relative_L2_limit=PARITY, metrics=dif)


def compare_three(v032, qv, cubic, quintic, reproduction):
    spread = compare(cubic, quintic)
    by_model = {name: {'V032': compare(v032, ref), 'CENTER_QV': compare(qv, ref)}
                for name, ref in (('LW_CUBIC', cubic), ('LW_QUINTIC', quintic))}
    gain = {}
    for channel in CHANNELS:
        absolute = {model: (metrics['V032'][channel]['difference_L2_SI']
                            - metrics['CENTER_QV'][channel]['difference_L2_SI'])
                    for model, metrics in by_model.items()}
        difference = spread[channel]['difference_L2_SI']
        gain[channel] = dict(qv_gain_L2_SI=absolute, improves_against_both=all(v > 0. for v in absolute.values()),
                             gain_exceeds_LW_reconstruction_difference_for_both=all(v > difference for v in absolute.values()))
    return dict(p55bo_reproduction=reproduction, LW_reconstruction_spread=spread, candidates_vs_LW=by_model,
                V032_vs_center_qv=compare(v032, qv), qv_gain=gain,
                qv_primary_B_Bx_By_gain_exceeds_LW_spread=all(gain[n]['gain_exceeds_LW_reconstruction_difference_for_both']
                                                             for n in ('B', 'Bx', 'By')),
                limited_to_same_prescribed_trajectory_direct_field=True,
                qv_continuity_and_Maxwell_constraints_certified=False, new_surface_or_feedback_evidence=False)
