"""Pinned observed distances, common-emission planning, and waveform checks."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from math import ceil, isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
DM = 'P55DM_CAUSAL_CROSSOVER_RESULTS.zip'
EP = 'P55EP_D320_G4_RESULTS.zip'
ER = 'P55ER_D650_G4_RESUME_RESULTS.zip'
ARCHIVE_PINS = {
    DM: '81f92a2373a09f5daab9bfc52664f459bc77f2d16edd14b869da1ff32dbe746e',
    EP: 'ae765c6810c440dd50cb10f4de764d604443214460b72a5f252ef98ba4271c4f',
    ER: '697e1decee7b62c7a45e226bf09e1a9e4a1c2515b63a75807751dcfb2feaf56d',
}
EXPECTED_NEW = {625: (1504, 3062), 700: (1660, 3373)}
WARPX_START_GIB = {625: 56., 700: 60.}
WARPX_ARENA_BYTES = 8 * 2**30
C = 299792458.
CLEAN = 'NO_FOREIGN_GPU_ACTIVITY_SAMPLED'
COMPONENTS = dict(E=slice(0,3), Ez=2, B=slice(3,6), Ex=0, Ey=1, Bx=3, By=4, Bz=5)


def _load_archive(name):
    contents = (HERE/'evidence'/name).read_bytes()
    if sha256(contents).hexdigest() != ARCHIVE_PINS[name]:
        raise ValueError(f'Sealed archived distance evidence differs: {name}')
    with ZipFile(BytesIO(contents)) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or z.testzip() is not None:
            raise ValueError(f'Invalid distance evidence ZIP: {name}')
        out = {member:z.read(member) for member in names}
    if name != DM:
        catalog = json.loads(out.pop('RESULT_CATALOG.json'))
        if set(catalog) != set(out) or any(sha256(out[k]).hexdigest()!=v for k,v in catalog.items()):
            raise ValueError(f'Archived result catalog differs: {name}')
    return out


def extend(case, times, distance_mm):
    """Translate the same passive probe along z and preserve the emitted window."""
    if case['study_distance'] != 'D320' or case['warpx_grids'] != [[168,168,860]] or case['steps'] != 1799:
        raise ValueError('Expected the sealed D320 axial reference geometry')
    new = deepcopy(case)
    old_point = np.asarray(case['probes_m'][0])
    probe = old_point.copy()
    probe[2] = -distance_mm / 1000.
    center = np.asarray(new['box_m']).mean(axis=0)
    t = np.asarray(times) + (np.linalg.norm(probe-center)-np.linalg.norm(old_point-center))/C
    h = (case['domain_m'][1][0]-case['domain_m'][0][0])/168.
    block = case['warpx_blocking_factor']
    extra = block*ceil((old_point[2]-probe[2])/(h*block))
    new['domain_m'][0][2] -= extra*h
    new['warpx_grids'][0][2] += extra
    tag = f'D{distance_mm}'
    new.update(case_id=case['case_id'].rsplit(':',1)[0]+':'+tag, study_distance=tag,
               probes_m=[probe.tolist()], steps=ceil(t[-1]/case['dt_s']))
    lo, hi = np.asarray(new['domain_m'])
    if (len(t)!=164 or np.minimum(probe-lo,hi-probe).min() <= 8*h
            or (new['warpx_grids'][0][2], new['steps']) != EXPECTED_NEW[distance_mm]):
        raise ValueError(f'Unexpected native mesh, observation clock or guard for {tag}')
    return new,t


def load_evidence():
    dm,ep,er = (_load_archive(k) for k in (DM,EP,ER))
    plan = json.loads(dm['PLAN.json'])
    scope320,scope650 = (json.loads(p['RUN_SCOPE.json']) for p in (ep,er))
    report320 = json.loads(ep['D320_REPORT.json'])
    report650 = json.loads(er['D650_RESUME_REPORT.json'])
    if (plan['probes_per_run']!=1 or plan['JefiPIC_source_steps']!=778
            or scope320['new_G4_PEC_completed']!=1 or not report320['source_quality_pass']
            or scope650['new_G4_PEC_completions']!=1 or scope650['original_WarpX_full_particle_count_gate']!='FAIL'
            or not report650['G4_source_quality']['passed']):
        raise ValueError('Archived G4 evidence no longer identifies the registered runs')
    record224 = json.loads(dm['WAVEFORM_EFFICIENCY.json'])['results']['D224']
    dm_gpu = json.loads(dm['PREFLIGHT.json'])['GPU']
    resumed_case = json.loads(er['PLAN.json'])['case']
    with np.load(BytesIO(dm['WARPX_D224_RETAINED.npz']),allow_pickle=False) as stored:
        w224 = dict(stored)
    with np.load(BytesIO(ep['D320_MATCHED_FIELDS.npz']),allow_pickle=False) as a, \
         np.load(BytesIO(er['D650_MATCHED_DIAGNOSTICS.npz']),allow_pickle=False) as b:
        x,y = dict(a),dict(b)
    if (not np.array_equal(x['point_m'],plan['cases']['D320']['probes_m'])
            or not np.array_equal(x['time_s'],plan['times']['D320'])
            or not np.array_equal(y['point_m'],resumed_case['probes_m'])
            or not np.array_equal(y['time_s'],json.loads(er['PLAN.json'])['times_s'])):
        raise ValueError('Archived matched D320/D650 physical probe clock differs')
    row320 = summarize(plan['cases']['D320'],x['G4_total_SI'],x['WarpX_total_SI'],np.ones(164,dtype=bool),True,
               report320['timing']['G4_process_s'],report320['timing']['archived_WarpX_process_s'],
               report320['timing']['G4_sampled_process_peak_GiB'],report320['timing']['archived_WarpX_sampled_process_peak_GiB'],
               bool(report320['timing']['checks']['G4_no_foreign_activity'] and report320['timing']['checks']['WarpX_no_foreign_activity']),
               'standalone archived process; P55EP', 'archived original WarpX initial arena')
    row650 = summarize(resumed_case,y['G4_total_SI'],y['WarpX_total_SI'],y['pre_loss_bracket'],False,
               report650['G4_process_wall_s'],report650['recovery']['WarpX_full_process_wall_s'],
               report650['G4_sampled_peak_GiB'],report650['recovery']['WarpX_sampled_peak_GiB'],False,
               'standalone archived process; P55ER resume', 'archived 8 GiB initial WarpX arena')
    cases = {n:(plan['cases'][n],np.asarray(plan['times'][n])) for n in ('D224','D320')}
    for distance in EXPECTED_NEW:
        new,t = extend(*cases['D320'],distance)
        cases[new['study_distance']] = (new,t)
    return cases, (row320,row650), w224, record224, plan['common_emission_window_s'], dm_gpu


def align_warpx(case, times, raw):
    """Align native output, independently retaining the strict count result."""
    clock = np.arange(case['steps']+1)*case['dt_s']
    if (not np.array_equal(raw['steps'],np.arange(len(clock)))
            or not np.array_equal(raw['field_t_s'],clock)
            or not np.array_equal(raw['point_m'],case['probes_m'])
            or raw['fields_SI'].shape!=(len(clock),1,6) or not np.isfinite(raw['fields_SI']).all()
            or raw['counts'].shape!=(len(clock),2) or not np.isfinite(raw['counts']).all()):
        raise ValueError('Native WarpX receiving clock, point, counts or fields differ')
    right = np.searchsorted(clock,times,side='right')
    if right.min()<1 or right.max()>=len(clock):
        raise ValueError('The requested receiving clock would extrapolate')
    left=right-1
    counts=raw['counts']
    expected=case['particles_per_species']
    if not np.all(counts[0]==expected) or np.any(counts<0) or not np.array_equal(counts,counts.astype(np.int64)):
        raise ValueError('Initial particle bank or native integer counts differ')
    failures=np.flatnonzero(np.any(counts!=expected,axis=1))
    clean=not len(failures)
    count_preserving = np.ones(times.shape,dtype=bool) if clean else right < failures[0]
    blend=(times-clock[left])/(clock[right]-clock[left])
    values=raw['fields_SI']
    aligned=values[left]+blend[:,None,None]*(values[right]-values[left])
    audit=dict(strict_particle_count_gate='PASS' if clean else 'FAIL', native_count_frames=len(clock),
               first_changed_count_step=int(failures[0]) if len(failures) else None,
               first_changed_count_t_s=float(clock[failures[0]]) if len(failures) else None,
               min_per_species=counts.min(axis=0).tolist(), finish_per_species=counts[-1].tolist(),
               native_count_changes_away_from_original=int(len(failures)),
               pre_first_change_receive_frames=int(np.count_nonzero(count_preserving)))
    return aligned,count_preserving,audit


def _metrics(candidate, reference):
    if not len(candidate):
        return {name:None for name in COMPONENTS}
    if candidate.shape!=reference.shape or not np.isfinite(candidate).all() or not np.isfinite(reference).all():
        raise ValueError('A compared distance waveform is malformed or nonfinite')
    result={}
    for name,index in COMPONENTS.items():
        base=reference[...,index]
        norm=float(np.linalg.norm(base))
        result[name]=float(np.linalg.norm(candidate[...,index]-base))/norm if norm else None
    return result


def summarize(case, ours, reference, mask, count_pass, g4_s, wx_s, g4_gpu, wx_gpu,
              clean_timing, mode, arena, count_audit=None):
    if len(ours)!=164 or np.asarray(mask).shape!=(164,):
        raise ValueError('Expected the original 164-frame emitted pulse')
    if not all(isfinite(x) and x>0 for x in (g4_s,wx_s)):
        raise ValueError('Missing or invalid measured runtime')
    full, subset=_metrics(ours,reference),_metrics(ours[mask],reference[mask])
    e_gate=all(full[k] is not None and full[k]<.05 for k in ('E','Ez'))
    return dict(distance_mm=int(case['study_distance'][1:]),WarpX_grid=case['warpx_grids'][0],
                WarpX_steps=case['steps'],G4_source_steps=778,G4_seconds=g4_s,WarpX_seconds=wx_s,
                G4_peak_GiB=g4_gpu,WarpX_peak_GiB=wx_gpu,
                E_relative_L2=full['E'],Ez_relative_L2=full['Ez'],B_relative_L2=full['B'],
                full_164_relative_L2=full, full_electric_gate_pass=e_gate,
                pre_first_change_frames=int(np.count_nonzero(mask)),pre_first_change_relative_L2=subset,
                strict_particle_count_gate='PASS' if count_pass else 'FAIL',clean_GPU_timing=clean_timing,
                valid_full_window_timed_comparison=bool(e_gate and count_pass and clean_timing),
                timing_G4_method=mode,WarpX_arena_configuration=arena,count_audit=count_audit,
                raw_wall_G4_over_WarpX=g4_s/wx_s)
