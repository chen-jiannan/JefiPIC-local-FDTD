"""The original B2 windows are compared to the preserved DY and mirror-LW arrays."""

import csv

import numpy as np

from ea_case import CASE_ID, EVIDENCE
from kit import DT, GROUPS, LABELS, OFFSETS, QualityError, arrays, dump, metrics, read, residual, same


def front_metrics(before,after,av):
    same(before['points'],av['patch_points'])
    same(after['points'],before['points'])
    same(after['times'],before['times'])
    np.testing.assert_array_equal(after['columns'],before['columns'])
    frames = np.arange(52,109)
    native = 2*frames
    same(after['times'][native],av['surface_times'][frames])
    normal_lw = -av['surface_incident_reference'][frames,:,0]
    truth = av['sigmaK_reference'][frames]
    output = {'early_frames':len(frames),'points':9,'first_time':after['times'][native[0]],
              'last_time':after['times'][native[-1]]}
    for name,values in (('P55DY',before),('P55EA',after)):
        sig = values['sigmaK'][native]
        normal = -values['incident'][native,:,0]
        flux = values['flux']
        err_inc = normal-normal_lw
        err_scat = sig[...,0]-normal-(truth[...,0]-normal_lw)
        scale = np.linalg.norm(truth[...,0])
        total = np.linalg.norm(err_inc+err_scat)**2
        parts = [np.sum(err_inc*err_inc),np.sum(err_scat*err_scat),2.*np.sum(err_inc*err_scat)]
        output[name] = {
            'normal_incident_minus_Ex':residual(normal,normal_lw),
            'total_sigma':residual(sig[...,0],truth[...,0]),
            'scattered_sigma_part':residual(sig[...,0]-normal,truth[...,0]-normal_lw),
            'tangential_K':residual(sig[...,1:],truth[...,1:]),
            'Ky':residual(sig[...,2],truth[...,2]),'Kz':residual(sig[...,3],truth[...,3]),
            'sigma_error_if_only_incident_normal_replaced_by_LW':np.linalg.norm(err_scat)/scale,
            'sigma_error_if_only_scattered_normal_replaced_by_LW':np.linalg.norm(err_inc)/scale,
            'sigma_squared_error_fraction_incident_scattered_cross':np.asarray(parts)/total if total else None,
            'six_face_flux_rms':dict(zip(values['columns'],np.sqrt(np.mean(flux**2,axis=0)))),
            'six_face_flux_peak_abs':dict(zip(values['columns'],np.max(np.abs(flux),axis=0)))}
    keys = ('normal_incident_minus_Ex','total_sigma','scattered_sigma_part','tangential_K','Ky','Kz')
    output['P55DY_to_P55EA_error_change_percentage_points'] = {}
    for k in keys:
        a,b = (output[name][k]['relative_L2'] for name in ('P55DY','P55EA'))
        output['P55DY_to_P55EA_error_change_percentage_points'][k] = None if a is None or b is None else (b-a)*100.
    return output


def compare(out,local,scatter,refs):
    av,_,aligned,bc,steps,hashes = refs
    matched = arrays(EVIDENCE/'MATCHED_DIRECT_AND_DY_SCATTER.npz')
    inc,sca = arrays(local/'INCIDENT.npz'),arrays(scatter/'SCATTERED.npz')
    for data in (inc,sca):
        same(data['times'],steps*DT)
        same(data['points'],av['points'])
    same(sca['aligned_times'],aligned['times'])
    same(sca['aligned_points'],aligned['points'])
    if (inc['original'].shape!=(91,27,6) or sca['original'].shape!=(91,27,6)
            or sca['aligned'].shape!=(3,91,9,6)):
        raise QualityError('Incomplete original or aligned waveforms')
    local_status = read(local/'LOCAL_AND_SOURCE_QUALITY.json')
    scatter_status = read(scatter/'SCATTER_QUALITY.json')
    if (local_status['local_advances']!=218 or local_status['surface_rows']!=217 or
            local_status['source']['status']!='PASS' or not scatter_status['no_early_wrap']):
        raise QualityError('Local or scatter stage lacks required coverage or V032 gates')
    if read(local/'SURFACE_HISTORY.json')['sha256']!=scatter_status['reused_surface_sha256']:
        raise QualityError('Scatter replay uses a different local history')

    rows = []

    def window(name,new,old,lw,clock,points):
        arms = {'P55EA_vs_LW':(new,lw),'P55DY_vs_LW':(old,lw),'P55EA_vs_DY':(new,old)}
        measured = {}
        for label,(a,b) in arms.items():
            measured[label] = metrics(a,b)
            for i,point in enumerate(points):
                for component,value in metrics(a[:,i],b[:,i]).items():
                    rows.append({'window':name,'comparison':label,'point_index':i,'x':point[0],
                                 'y':point[1],'z':point[2],'component':component,**value})
        change = {}
        for k in ('E','B',*LABELS):
            a,b = (measured[label][k]['relative_L2'] for label in ('P55DY_vs_LW','P55EA_vs_LW'))
            change[k] = (b-a)*100 if a is not None and b is not None else None
        return {'frames':len(clock),'points':len(points),'first_time':clock[0],'last_time':clock[-1],
                'P55DY_to_P55EA_error_change_percentage_points':change,**measured}

    windows = {}
    windows['original_incident'] = window('original_incident',inc['original'],matched['DY_incident'],
                                          matched['LW'],inc['times'],inc['points'])
    windows['original_scattered'] = window('original_scattered',sca['original'],matched['DY_scattered'],
                                           bc['LW'],sca['times'],sca['points'])
    for i,(group,offset) in enumerate(zip(GROUPS,OFFSETS)):
        name = group+'_scattered'
        windows[name] = window(name,sca['aligned'][i],matched['DY_aligned_scattered'][i],aligned['LW'][i],
                               aligned['times'][i],aligned['points'][i])
        windows[name]['offset_coarse_steps'] = offset
        windows[name]['point_indices_from_original'] = aligned['original_observer_indices'][i]
    gates = {}
    for name,result in windows.items():
        values = result['P55EA_vs_LW']
        gates[name] = {k:values[k]['relative_L2'] is not None and values[k]['relative_L2']<.05 for k in ('E','B')}
    surface = arrays(local/'CENTRAL_SURFACE.npz')
    old = arrays(EVIDENCE/'DY_CENTRAL_SURFACE.npz')
    wall = front_metrics(old,surface,av)
    with (out/'POINT_AND_VECTOR_METRICS.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/'B2_COMPARISON_WAVEFORMS.npz',original_times=inc['times'],points=av['points'],
        original_incident=inc['original'],original_scattered=sca['original'],aligned_scattered=sca['aligned'],
        aligned_times=aligned['times'],aligned_points=aligned['points'],
        DY_incident=matched['DY_incident'],DY_scattered=matched['DY_scattered'],
        DY_aligned_scattered=matched['DY_aligned_scattered'],LW_incident=matched['LW'],
        LW_scattered=bc['LW'],LW_aligned_scattered=aligned['LW'],DZ_direct_overlap=matched['DZ_G4'])
    passed = all(all(pair.values()) for pair in gates.values())
    dump(out/'B2_ALL_FACE_QUADRATURE_REPORT.json',{'case_id':CASE_ID,'measurement_completed':True,
        'status':'MEASURED_SCOPED_E_B_TARGETS_MET' if passed else 'MEASURED_E_B_TARGETS_NOT_MET',
        'windows':windows,'relative_L2_below_5_percent':gates,'front_normal_and_central_sigma_K':wall,
        'all_scatter_windows_E_B_below_5_percent':all(all(v.values()) for k,v in gates.items() if k.endswith('scattered')),
        'source_and_local_quality':local_status,'scatter_quality':scatter_status,
        'pre_local_comparison':read(local/'PRE_LOCAL_COMPARISON.json'),
        'reference_hashes':hashes,'historical_DY_controller_result_preserved':2,
        'candidate':'V032 and natural half clock with the P55DZ uniform in-plane G4 current integration',
        'comparison_scope':'aggregate E/B relative L2 use 5%; surface, individual components and points remain explicit',
        'new_A_runs':0,'new_C_runs':0,'new_LW_queries':0,'new_Boris_steps':0,
        'new_WarpX_steps':0,'production_adopted':False})
    return 0 if passed else 3
