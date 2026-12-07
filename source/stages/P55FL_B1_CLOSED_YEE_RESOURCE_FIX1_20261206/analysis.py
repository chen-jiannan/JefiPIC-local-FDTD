"""Unfiltered pointwise and aggregate error against the analytic plane."""
import csv
import numpy as np

from common import dump, QualityFailure


def metric(value,reference):
    d = value-reference
    den = float(np.linalg.norm(reference))
    err = float(np.linalg.norm(d))
    return {'relative_L2':err/den if den>1e-14 else None,'absolute_L2':err,
            'reference_L2':den,'max_abs':float(np.max(np.abs(d)))}


def calculate_table(a,b,channels,group):
    rows = []
    result = {}
    for name,col in channels.items():
        aggregate = metric(a[...,col],b[...,col])
        result[name] = aggregate
        rows.append({'quantity':group,'component':name,'point':'all',**aggregate})
        for p in range(a.shape[1]):
            row = metric(a[:,p,col],b[:,p,col])
            rows.append({'quantity':group,'component':name,'point':p,**row})
    return result,rows


def analyses(out,cfg,study,fields,engineering):
    ecols = {'E':slice(0,3),'B':slice(3,6),**dict(zip(('Ex','Ey','Ez','Bx','By','Bz'),range(6)))}
    scols = {'sigma':0,'K':slice(1,4),**dict(zip(('Kx','Ky','Kz'),range(1,4)))}
    vectors,rows = calculate_table(fields['scattered'],fields['scattered_exact'],ecols,'scattered')
    surface,srows = calculate_table(fields['sigma_K'],fields['sigma_K_exact'],scols,'surface_total')
    reflected,rrows = calculate_table(fields['sigma_K']-fields['sigma_K_incident'],
                                      fields['sigma_K_exact']-fields['sigma_K_incident'],
                                      scols,'surface_reflected_increment')
    if any(vectors[k]['relative_L2'] is None for k in ecols):
        raise QualityFailure('Reference has an unresolved reflected component')
    threshold = cfg['vector_target_relative_L2']
    field_flags = {k:vectors[k]['relative_L2']<threshold for k in ('E','B')}
    component_flags = {k:vectors[k]['relative_L2']<threshold for k in ecols if k not in field_flags}
    surface_flags = {k:surface[k]['relative_L2'] is not None and surface[k]['relative_L2']<threshold
                     for k in ('sigma','K')}
    passed = all(field_flags.values())
    with (out/'POINT_AND_COMPONENT_METRICS.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows+srows+rrows)
    report = {'case_id':cfg['case_id'],
              'status':'SCOPED_B1_SCATTERED_VECTOR_TARGETS_MET' if passed else 'SCOPED_B1_SCATTERED_VECTOR_TARGET_NOT_MET',
              'scientific_measurement_completed':True,
              'reference':'independent analytic oblique reflected plane pulse in normalized c=epsilon0=mu0=1',
              'surface_window':study['surface_window'],'scatter_window':study['scatter_window'],
              'surface_frames':len(fields['surface_times']),'scatter_frames':len(fields['scatter_times']),
              'surface_patch_points':fields['surface_points'],'scatter_points':fields['scatter_points'],
              'aggregate_errors':{'scattered':vectors,'surface_total':surface,'surface_reflected_increment':reflected},
              'targets_strictly_below_5percent':{'scattered_primary':field_flags,
                    'scattered_component_diagnostic':component_flags,'surface_total_diagnostic':surface_flags},
              'per_component_and_per_point':'POINT_AND_COMPONENT_METRICS.csv','history_and_boundary_quality':engineering,
              'full_ABC_certification':False,'production_adopted':False,
              'new_particle_deposition':0,'new_particle_push':0,'new_C_or_B2_runs':0}
    dump(out/'B1_OBLIQUE_REPORT.json',report)
    print('B1 scattered E/B %',*[100*vectors[k]['relative_L2'] for k in ('E','B')],flush=True)
    print('B1 sigma/K %',*[100*surface[k]['relative_L2'] for k in ('sigma','K')],flush=True)
    return 0 if passed else 3
