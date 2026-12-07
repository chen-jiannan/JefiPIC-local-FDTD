#!/usr/bin/env python3
"""Run or reuse one single-layer Yee replay of the frozen oblique PEC benchmark."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np

from analysis import calculate_table, metric
from case import PlanePulse, analytic_controls, archived_geometry, plan
from common import (HERE, STAGE as BG_ROOT, V036, EvidenceConflict, QualityFailure,
                    ResourceBlocked, dump, preflight, read_json, save_npz, sha, verify_hashes)


STAGE = BG_ROOT.parent / 'p55fl_b1_closed_yee'
OLD_MANIFEST = '6ae734528df5c07e1c877c995c48904889b5d02e97d79bd110d3e7683804b137'
OLD_CONTRACT = '39247426d908f0fc52684f92fb9c442c3efa03a86660623769a95a43ed7555ee'
OLD_ZIP = 'P55BG_B1_OBLIQUE_RESULTS.zip'
RESULT_ZIP = 'P55FL_B1_CLOSED_YEE_RESOURCE_FIX1_RESULTS.zip'
FIELDS = 'B1_OBLIQUE_FIELDS.npz'
REPORT = 'B1_OBLIQUE_REPORT.json'
CORE = ('analysis.py', 'case.py', 'common.py', 'CONTRACT.json', 'experiment.py',
        'native_replay.py', 'report_json.py', 'closed_experiment.py', 'closed_replay.py',
        'yee_sigma.py', 'evidence/BB_GEOMETRY.npz', 'evidence/BD_NEAR_POINTS.npy')
ELECTRO = {'E': slice(0, 3), 'B': slice(3, 6),
           **dict(zip(('Ex', 'Ey', 'Ez', 'Bx', 'By', 'Bz'), range(6)))}
SURFACE = {'sigma': 0, 'K': slice(1, 4), **dict(zip(('Kx', 'Ky', 'Kz'), range(1, 4)))}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


@contextmanager
def exclusive(path):
    import fcntl

    with path.open('a', encoding='utf-8') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise EvidenceConflict('This P55FL configuration already has a replay active') from error
        yield


def normalize_expected(cfg, geometry, points, study):
    """Recreate only the frozen analytic targets, not either measured waveform."""
    patch = geometry['patch']
    surface_points, normals = geometry['xyz'][patch], geometry['normal'][patch]
    a, b = study['surface_steps']
    c, d = study['scatter_steps']
    surface_times = np.arange(a, b + 1) * cfg['local_dt']
    scatter_times = np.arange(c, d + 1) * cfg['local_dt']
    pulse = PlanePulse(cfg)
    e_b = pulse.fields(surface_points, surface_times)
    inc_sigma = np.sum(e_b[..., :3] * normals, axis=-1)[..., None]
    return {'surface_points': surface_points, 'surface_times': surface_times,
            'scatter_points': points, 'scatter_times': scatter_times,
            'sigma_K_exact': pulse.exact_surface(surface_points, normals, surface_times),
            'sigma_K_incident': np.concatenate((inc_sigma, np.cross(normals, e_b[..., 3:])), axis=-1),
            'scattered_exact': pulse.fields(points, scatter_times, True)}


def unpack_npz(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as source:
        return {name: source[name] for name in source.files}


def verify_fields(data, expected):
    for name, reference in expected.items():
        value = data.get(name)
        if (value is None or value.shape != reference.shape or not np.isfinite(value).all()
                or not np.allclose(value, reference, atol=2e-14, rtol=2e-13)):
            raise EvidenceConflict('Frozen analytic input, reference, geometry or window differs: ' + name)
    for name, reference in (('sigma_K', 'sigma_K_exact'), ('scattered', 'scattered_exact')):
        value = data.get(name)
        if value is None or value.shape != expected[reference].shape or not np.isfinite(value).all():
            raise EvidenceConflict('Missing or invalid measured waveform: ' + name)


def checked_baseline(read, cfg, expected):
    seal = json.loads(read('COMPLETE.json'))
    if seal.get('identity') != OLD_MANIFEST or seal.get('exit_code') not in (0, 3):
        raise EvidenceConflict('The baseline is not the completed, registered P55BG replay')
    input_hashes = json.loads(read('INPUT_HASHES.json'))
    if input_hashes != cfg['locked_files']:
        raise EvidenceConflict('P55BG locked physics differs from the current replay contract')
    raw_fields, raw_report = read(FIELDS), read(REPORT)
    for name, raw in ((FIELDS, raw_fields), (REPORT, raw_report)):
        if seal.get('files', {}).get(name) != digest(raw):
            raise EvidenceConflict('P55BG completion hash differs: ' + name)
    old_report = json.loads(raw_report)
    if (old_report.get('case_id') != cfg['case_id'] or not old_report.get('scientific_measurement_completed')
            or old_report.get('new_particle_deposition') != 0 or old_report.get('new_particle_push') != 0):
        raise EvidenceConflict('P55BG baseline lacks the expected analytic-only completion evidence')
    data = unpack_npz(raw_fields)
    verify_fields(data, expected)
    for group, name, channel, refname in (
            ('scattered', 'E', slice(0, 3), 'scattered_exact'),
            ('scattered', 'B', slice(3, 6), 'scattered_exact'),
            ('surface_total', 'sigma', 0, 'sigma_K_exact'),
            ('surface_total', 'K', slice(1, 4), 'sigma_K_exact')):
        measured_name = 'scattered' if group == 'scattered' else 'sigma_K'
        value = metric(data[measured_name][..., channel], data[refname][..., channel])['relative_L2']
        recorded = old_report['aggregate_errors'][group][name]['relative_L2']
        if value is None or recorded is None or not np.isclose(value, recorded, atol=2e-13, rtol=2e-12):
            raise EvidenceConflict('P55BG reported metrics disagree with archived waveforms: ' + name)
    return data, {'fields_sha256': digest(raw_fields), 'report_sha256': digest(raw_report),
                  'baseline_manifest_sha256': OLD_MANIFEST, 'baseline_exit_code': seal['exit_code']}


def baseline_path(explicit):
    if explicit is not None:
        return explicit.expanduser().resolve()
    old_run = BG_ROOT / 'experiments' / OLD_MANIFEST[:20]
    if (old_run / 'COMPLETE.json').is_file():
        return old_run
    for item in (*sorted(old_run.glob('report_*/' + OLD_ZIP), reverse=True),
                 BG_ROOT / OLD_ZIP, V036 / OLD_ZIP, HERE / 'evidence' / OLD_ZIP):
        if item.is_file():
            return item
    raise EvidenceConflict('Completed P55BG archive not found. Supply --baseline with the original '
                           'P55BG result ZIP or sealed experiment directory. The replay has not started.')


def load_baseline(cfg, expected, explicit):
    source = baseline_path(explicit)
    if source.is_dir():
        data, evidence = checked_baseline(lambda name: (source / name).read_bytes(), cfg, expected)
    elif source.is_file():
        with zipfile.ZipFile(source) as z:
            entries = z.namelist()
            if len(set(entries)) != len(entries) or digest(z.read('package/MANIFEST.json')) != OLD_MANIFEST:
                raise EvidenceConflict('P55BG ZIP has conflicting members or an unexpected package hash')
            catalog = json.loads(z.read('results/RESULT_CATALOG.json'))

            def read(name):
                member = 'results/' + name
                if z.getinfo(member).file_size > 16 * 2**20:
                    raise EvidenceConflict('Unexpectedly large P55BG metadata or waveform: ' + name)
                raw = z.read(member)
                if catalog.get(name) != digest(raw):
                    raise EvidenceConflict('P55BG result-catalog hash differs: ' + name)
                return raw

            data, evidence = checked_baseline(read, cfg, expected)
    else:
        raise EvidenceConflict('Requested P55BG baseline path is missing: ' + str(source))
    return data, {**evidence, 'baseline_path': str(source)}


def identity(delivery):
    try:
        core = {path: delivery[path] for path in CORE}
    except KeyError as error:
        raise EvidenceConflict('A sealed replay input is missing from MANIFEST.json') from error
    # These three byte-verified substitutions change resource policy only.
    # Keep the original experiment lock and reuse its sealed numerical results.
    resource_replacements = {
        'case.py': ('f1937004eaab0c754f47acb0fd7f7dc175bed412097e2083a265a3cea26b0331',
                    '230765db405bba98aeb0dd99e311baa1ee54d3874152e3946c9b650bef590eb6'),
        'common.py': ('d6e55ebc30b2044c08f31c851077ec98da0be6c724db280e1f2f5407ec2d2b83',
                      '8264e6bfbe7622dd1c92626d6b65b096706811162fd31ef6b4247f6bf493e9f1'),
        'experiment.py': ('f63a8a3be7c221cc401526f162e3ab381505c040f0eb6b73aedcf36e91172188',
                          'a5081b29016e3bddb13a0da673e261b4234e091aa6c17cf07b45d7bf020e1896'),
    }
    for path, (fixed, original) in resource_replacements.items():
        if core[path] == fixed:
            core[path] = original
    return digest(json.dumps(core, sort_keys=True).encode())


def recover(experiment, key):
    receipts = sorted(experiment.glob('attempt_*/CANDIDATE_COMPLETE.json'))
    if len(receipts) > 1:
        raise EvidenceConflict('Multiple completed FL replay attempts require review before reuse')
    if not receipts:
        return None
    seal = read_json(receipts[0])
    if seal.get('identity') != key or seal.get('exit_code') not in (0, 3):
        raise EvidenceConflict('FL completion identity or scientific status differs')
    verify_hashes(seal['files'], receipts[0].parent)
    return receipts[0].parent


def compute(cfg, study, experiment, report, geometry, points, obs, key, scope):
    gpu = preflight(report, study)
    work = experiment / ('attempt_' + timestamp())
    work.mkdir()
    scope['attempt_directory'] = str(work)
    print('P55FL starting one analytic local replay in ' + str(work), flush=True)
    from closed_experiment import run_candidate

    scope['new_local_replays_launched'] = 1
    rc = run_candidate(cfg, work, study, gpu, geometry, points, obs, key)
    verify_hashes(cfg['locked_files'])
    candidate_report = read_json(work / REPORT)
    if rc not in (0, 3) or not candidate_report.get('scientific_measurement_completed'):
        raise QualityFailure('The numerical run did not produce a complete analytic comparison')
    file_hashes = {p.name: sha(p) for p in work.iterdir() if p.is_file() and p.name.endswith(('.npz', '.csv', '.json'))}
    dump(work / 'CANDIDATE_COMPLETE.json', {'identity': key, 'exit_code': rc, 'files': file_hashes})
    return work


def compare(cfg, expected, baseline, measured, engineering, out):
    verify_fields(measured, expected)
    if engineering.get('local_replay_count') != 1 or not engineering.get('closed_flux_pass'):
        raise QualityFailure('Candidate does not certify a single local replay with closed flux')
    if engineering.get('closed_flux_checks') != engineering.get('surface_finalized_frames'):
        raise QualityFailure('The candidate did not check flux on every published surface frame')
    old_same = measured.get('sigma_K_two_layer_same_replay')
    if old_same is None or old_same.shape != measured['sigma_K'].shape or not np.isfinite(old_same).all():
        raise QualityFailure('Missing the unchanged two-layer surface control on the candidate replay')
    old_surface_matches = {
        name: np.allclose(old_same[..., col], baseline['sigma_K'][..., col], rtol=2e-10, atol=2e-11)
        for name, col in SURFACE.items() if name in ('sigma', 'K')}
    k_same_replay = bool(np.array_equal(measured['sigma_K'][..., 1:], old_same[..., 1:]))
    groups = (('surface_total', 'sigma_K', 'sigma_K_exact', SURFACE),
              ('surface_reflected_increment', 'sigma_K', 'sigma_K_exact', SURFACE),
              ('scattered', 'scattered', 'scattered_exact', ELECTRO))
    results = {}
    rows = []
    for name, data_key, ref_key, channels in groups:
        ref = expected[ref_key]
        inc = expected['sigma_K_incident'] if name == 'surface_reflected_increment' else 0
        old, new = baseline[data_key] - inc, measured[data_key] - inc
        recorded = {}
        for label, value, truth in (('P55BG_two_layer_vs_analytic', old, ref - inc),
                                    ('P55FL_closed_yee_vs_analytic', new, ref - inc),
                                    ('P55FL_vs_P55BG', new, old)):
            scores, points = calculate_table(value, truth, channels, name)
            recorded[label] = scores
            rows.extend({'comparison': label, **row} for row in points)
        results[name] = recorded
    with (out / 'PAIRED_POINT_AND_COMPONENT_METRICS.csv').open('w', encoding='utf-8-sig', newline='') as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    target = cfg['vector_target_relative_L2']
    gates = {}
    for group, quantities in (('surface_total', ('sigma', 'K')),
                              ('surface_reflected_increment', ('sigma', 'K')), ('scattered', ('E', 'B'))):
        scores = results[group]['P55FL_closed_yee_vs_analytic']
        gates[group] = {k: scores[k]['relative_L2'] is not None and scores[k]['relative_L2'] < target for k in quantities}
    parity = all(old_surface_matches.values()) and k_same_replay
    report = {'status': 'P55FL_SCOPED_TARGETS_MET' if parity and all(gates['scattered'].values())
              else ('P55FL_SCATTERED_TARGET_NOT_MET' if parity else 'P55FL_REPLAY_CONTROL_NOT_MET'),
              'scientific_measurement_completed': True, 'original_P55BG_case_id': cfg['case_id'],
              'compared_surface_frames': len(expected['surface_times']),
              'compared_scatter_frames': len(expected['scatter_times']),
              'baseline_surface_patch_reproduced': old_surface_matches,
              'candidate_K_equals_two_layer_replay_K_exactly': k_same_replay,
              'max_abs_K_change_from_same_replay': float(np.max(np.abs(measured['sigma_K'][..., 1:] - old_same[..., 1:]))),
              'targets_below_relative_L2': target, 'candidate_targets': gates,
              'aggregate_errors': results, 'candidate_numerical_quality': engineering,
              'main_criterion': 'Both scattered field vector differences strictly below 5%, with replay controls met. '
                                'Surface quantities are reported individually.'}
    dump(out / 'FL_CLOSED_YEE_REPORT.json', report)
    save_npz(out / 'P55BG_ARCHIVED_WAVEFORMS.npz', sigma_K=baseline['sigma_K'], scattered=baseline['scattered'])
    for group, names in (('surface_total', ('sigma', 'K')), ('surface_reflected_increment', ('sigma', 'K')),
                         ('scattered', ('E', 'B'))):
        print('P55FL', group, 'old / single-layer (%)',
              {k: [100 * comp[k]['relative_L2'] if comp[k]['relative_L2'] is not None else None
                   for comp in (results[group]['P55BG_two_layer_vs_analytic'],
                                results[group]['P55FL_closed_yee_vs_analytic'])] for k in names}, flush=True)
    return report['status'], 0 if parity and all(gates['scattered'].values()) else 3


def package(report, candidate, identity_key):
    result = report / RESULT_ZIP
    files = {p.name: p for p in report.iterdir() if p.is_file() and p.suffix in ('.json', '.csv', '.txt', '.npz')}
    if candidate is not None:
        files.update({'candidate/' + p.name: p for p in candidate.iterdir() if p.is_file()
                      and p.suffix in ('.json', '.csv', '.txt', '.npz')})
    catalog = {name: sha(path) for name, path in sorted(files.items())}
    dump(report / 'RESULT_CATALOG.json', {'identity': identity_key, 'member_hashes': catalog})
    with zipfile.ZipFile(result, 'x', zipfile.ZIP_DEFLATED) as z:
        for label, path in sorted(files.items()):
            z.write(path, 'results/' + label)
        z.write(report / 'RESULT_CATALOG.json', 'results/RESULT_CATALOG.json')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='check original B1 sources, windows and archives without a GPU')
    mode.add_argument('--run', action='store_true', help='run or reuse the one single-layer local replay')
    parser.add_argument('--baseline', type=Path, help='relocated original P55BG result ZIP or sealed results directory')
    args = parser.parse_args()
    report = STAGE / ('report_' + timestamp())
    report.mkdir(parents=True)
    scope = {'run_requested': args.run, 'scientific_measurement_completed': False,
             'new_local_replays_launched': 0, 'new_particle_steps': 0, 'new_WarpX_runs': 0,
             'new_B2_or_C_runs': 0, 'reused_FL_candidate': False}
    started = time.monotonic()
    key = candidate = None
    try:
        delivery = read_json(HERE / 'MANIFEST.json')['files']
        verify_hashes(delivery, HERE)
        if sha(HERE / 'CONTRACT.json') != OLD_CONTRACT:
            raise EvidenceConflict('The FL replay does not use the frozen P55BG physical contract')
        key = identity(delivery)
        cfg = read_json(HERE / 'CONTRACT.json')
        locked = verify_hashes(cfg['locked_files'])
        dump(report / 'INPUT_HASHES.json', locked)
        geometry, points, obs = archived_geometry(cfg)
        study = plan(cfg, geometry, points)
        dump(report / 'GEOMETRIC_PREFLIGHT.json', study)
        dump(report / 'ANALYTIC_CONTROLS.json', analytic_controls(cfg, geometry, points, study))
        expected = normalize_expected(cfg, geometry, points, study)
        baseline, provenance = load_baseline(cfg, expected, args.baseline)
        dump(report / 'P55BG_BASELINE_AUDIT.json', provenance)
        scope.update(identity=key, package_manifest_sha256=sha(HERE / 'MANIFEST.json'))
        print('P55FL verified original P55BG geometry, pulse, windows and sealed baseline', flush=True)
        if args.check:
            scope['status'], rc = 'P55FL_PREFLIGHT_COMPLETE', 0
        else:
            experiment = STAGE / 'experiments' / key[:20]
            experiment.mkdir(parents=True, exist_ok=True)
            with exclusive(experiment / 'ACTIVE.lock'):
                candidate = recover(experiment, key)
                if candidate is None:
                    candidate = compute(cfg, study, experiment, report, geometry, points, obs, key, scope)
                else:
                    scope['reused_FL_candidate'] = True
                    print('P55FL reused sealed numerical result from ' + str(candidate), flush=True)
                scope['candidate_directory'] = str(candidate)
                measured = unpack_npz((candidate / FIELDS).read_bytes())
                engineering = read_json(candidate / REPORT)['history_and_boundary_quality']
                scope['status'], rc = compare(cfg, expected, baseline, measured, engineering, report)
                scope['scientific_measurement_completed'] = True
    except (ResourceBlocked, QualityFailure, EvidenceConflict) as error:
        rc = {ResourceBlocked: 4, QualityFailure: 3, EvidenceConflict: 5}[type(error)]
        scope.update(status=type(error).__name__, error=str(error))
        print(str(error), flush=True)
    except KeyboardInterrupt:
        scope['status'], rc = 'INTERRUPTED', 130
    except Exception as error:
        name = type(error).__name__
        allocation_failed = (name in ('OutOfMemoryError', 'MemoryError')
                             or (name in ('CUDARuntimeError', 'CudaAPIError')
                                 and getattr(error, 'status', getattr(error, 'code', None)) == 2))
        rc = 4 if allocation_failed else 2
        scope.update(status='ResourceBlocked' if allocation_failed else 'EXECUTION_OR_INPUT_FAILED',
                     error=repr(error))
        (report / 'TRACEBACK.txt').write_text(traceback.format_exc(), encoding='utf-8')
        traceback.print_exc()
    if candidate is None and 'attempt_directory' in scope:
        candidate = Path(scope['attempt_directory'])
    scope.update(execution_exit_code=rc, wall_seconds=time.monotonic() - started)
    dump(report / 'RUN_SCOPE.json', scope)
    print('RESULT_ZIP:', package(report, candidate, key), flush=True)
    print('PYTHON_EXIT_CODE:', rc, flush=True)
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
