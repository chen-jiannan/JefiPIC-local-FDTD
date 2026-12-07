"""Report full A, its exact DY overlap and independent numerical gates."""

import csv

import numpy as np

import kit
from dz_case import CASE, CHECK_FRAMES, parity


def score(out, stage, ref, parents):
    measured = kit.arrays(stage/'A_MEASURED.npz')
    np.testing.assert_array_equal(measured['points'],ref['points'])
    np.testing.assert_array_equal(measured['times'],ref['times'])
    np.testing.assert_array_equal(measured['control_frames'],CHECK_FRAMES)
    if (measured['G4'].shape!=(288,76,6) or measured['G8_controls'].shape!=(8,76,6)
            or measured['cyclic_G4_controls'].shape!=(8,2,76,6)):
        raise kit.QualityError('Incomplete A waveform or numerical control samples')
    f = measured['G4']
    g4 = f[list(CHECK_FRAMES)]
    truth = ref['LW']
    previous = ref['P55AA_NATIVE_MIDPOINT']
    ti, pi = ref['overlap_time_index'],ref['overlap_points_index']
    now_sub, lw_sub = f[ti][:,pi],truth[ti][:,pi]
    dy = ref['P55DY_incident']
    cases = {
        'full_A_G4_vs_LW':(f,truth), 'full_A_P55AA_vs_LW':(previous,truth),
        'overlap_G4_vs_LW':(now_sub,lw_sub), 'overlap_DY_vs_LW':(dy,lw_sub),
        'overlap_G4_vs_DY':(now_sub,dy),
    }
    banks = {name:kit.metrics(a,b) for name,(a,b) in cases.items()}
    full_threshold = {k:v['relative_L2'] is not None and v['relative_L2']<.05
                      for k,v in banks['full_A_G4_vs_LW'].items()}
    full_gate = {k:full_threshold[k] for k in ('E','B')}
    full_six = {k:full_threshold[k] for k in kit.LABELS}
    overlap_gate = {k:banks['overlap_G4_vs_LW'][k]['relative_L2'] is not None and
                    banks['overlap_G4_vs_LW'][k]['relative_L2']<.05 for k in ('E','B')}
    np.testing.assert_array_equal(measured['rotations'],[(1,2,0),(2,0,1)])
    rotation = {}
    for i,r in enumerate(measured['rotations']):
        target = g4[...,r.tolist()+[int(k)+3 for k in r]]
        rotation[','.join(map(str,r))] = parity(measured['cyclic_G4_controls'][:,i],target)
    refinement = kit.metrics(g4,measured['G8_controls'])
    # Accuracy budget of the quadrature comparison, independent of the 5% LW target.
    refinement_gate = all(refinement[k]['relative_L2'] is not None and
                          refinement[k]['relative_L2']<=.0025 for k in ('E','B'))
    source = kit.read(stage/'SOURCE_QUALITY.json')
    passed = (all(full_gate.values()) and all(overlap_gate.values()) and
              all(r['pass'] for r in rotation.values()) and refinement_gate and source['status']=='PASS')
    rows = []
    for name,(a,b) in cases.items():
        for j in range(b.shape[1]):
            index = int(pi[j]) if name.startswith('overlap') else j
            for k,v in kit.metrics(a[:,j],b[:,j]).items():
                rows.append({'scope':name,'A_observer_index':index, 'x':ref['points'][index,0],
                             'y':ref['points'][index,1],'z':ref['points'][index,2],
                             'component':k,**v})
    with (out/'A_POINT_METRICS.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/'A_COMPARISON_WAVEFORMS.npz',**measured,LW=truth,P55AA_NATIVE_MIDPOINT=previous,
        P55DY_incident=dy,P55DY_times=ref['P55DY_times'],P55DY_points=ref['P55DY_points'],
        overlap_time_index=ti,overlap_points_index=pi,release_times=ref['release_times'])
    report = {'case_id':CASE,'status':'SCOPED_A_VECTOR_TARGETS_MET' if passed else 'MEASURED_A_TARGET_OR_CONTROL_UNMET',
        'measurement_completed':True,'full_A_shape':[288,76,6],'exact_DY_overlap_shape':[91,27,6],
        'metrics':banks,'full_A_aggregate_E_B_below_5_percent':full_gate,'per_component_below_5_percent':full_six,
        'overlap_aggregate_E_B_below_5_percent':overlap_gate,'cyclic_permutations_on_real_A':rotation,
        'controls_A_frame_indices_zero_based':CHECK_FRAMES,'quadrature_G4_vs_G8':refinement,
        'quadrature_G4_G8_E_B_at_most_0_25_percent':refinement_gate,'source':source,'archive_provenance':parents,
        'B2_and_C_new_measurements':0,'LW_new_queries':0,'Boris_new_steps':0,'full_ABC_certification':False,
        'scope':'Full-band relative L2; only aggregate E and B enter vector accuracy gates. DY is a paired diagnostic, not a parity requirement.'}
    kit.dump(out/'A_FACE_QUADRATURE_REPORT.json',report)
    print('P55DZ',report['status'],{k:banks['full_A_G4_vs_LW'][k]['relative_L2'] for k in ('E','B')},flush=True)
    return 0 if passed else 3
