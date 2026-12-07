"""One analytic incident case using the original local, mapper and scattering operators."""
import csv
import importlib
import math
import os
from pathlib import Path
import sys
import time
import types

import numpy as np

from analysis import analyses
from case import PlanePulse
from common import (GIB, GPU_RUNTIME_RESERVE_GIB, QualityFailure, EvidenceConflict, ResourceBlocked,
                    array_sha, dump, runtime_resources, save_npz, sha)
from native_replay import allocate, boundary_indices, native_query, store_interval, mapped_boundary, control


def cuda_and_imports(cfg,out,study,gpu):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    os.environ['NUMBA_CACHE_DIR'] = str(out/'numba_cache')
    runtime = Path(cfg['runtime'])
    host_pkg = runtime/'vendor/local_fdtd'
    sys.path[:0] = [str(cfg['jefi_root']),str(runtime),str(host_pkg)]
    try:
        import ray
    except ImportError:
        sys.modules['ray'] = types.ModuleType('ray')
    import cupy as cp
    import numba
    bus = str(cp.cuda.Device(0).pci_bus_id)
    if bus.lower()[-7:]!=gpu['pci.bus_id'].lower()[-7:]:
        raise EvidenceConflict('Actual CUDA device PCI differs from selected UUID')
    resources = runtime_resources(cp)
    free = resources['GPU_free_GiB']
    pool_limit = int(max(0.,free-GPU_RUNTIME_RESERVE_GIB)*GIB)
    dump(out/'ACTUAL_RUNTIME.json',{'GPU':gpu,'actual_PCI':bus,'after_context':resources,
                                    'required_after_context_GiB':study['startup_GPU_free_GiB'],
                                    'GPU_runtime_reserve_GiB':GPU_RUNTIME_RESERVE_GIB,
                                    'CuPy_pool_limit_GiB':pool_limit/GIB,
                                    'Python':sys.version,'NumPy':np.__version__,'CuPy':cp.__version__,
                                    'Numba':numba.__version__})
    if free<study['startup_GPU_free_GiB']:
        raise ResourceBlocked(f"Free after CUDA init {free:.3f} GiB, need {study['startup_GPU_free_GiB']:.3f} GiB")
    cp.get_default_memory_pool().set_limit(size=pool_limit)
    names = ('jefipic_local_fdtd.case','jefipic_local_fdtd.solver3d','jefipic_support.streaming_local',
             'jefipic_support.source_mapper','jefipic_support.jefimenko_state',
             'jefipic_support.helpers','vendor.fdtd_core','EMsolver.solver','EMsolver.cuda_functions')
    mods = [importlib.import_module(n) for n in names]
    exports = {}
    for m in mods:
        path = str(Path(m.__file__).resolve())
        digest = sha(path)
        if cfg['locked_files'].get(path)!=digest:
            raise EvidenceConflict('Unexpected physical import: '+path)
        exports[m.__name__] = {'path':path,'sha256':digest}
    if mods[-2].Jefimenko_kernel is not mods[-1].Jefimenko_kernel:
        raise EvidenceConflict('Stock solver kernel identity differs')
    dump(out/'ACTUAL_IMPORTS.json',exports)
    return cp,host_pkg,mods


def run(cfg,out,study,gpu,geometry,points,obs,key):
    start = time.monotonic()
    cp,host_pkg,mods = cuda_and_imports(cfg,out,study,gpu)
    Case,Solver,Streaming,Mapping,Mutable,_,_,EM,CF = mods
    kernel = CF.Jefimenko_kernel
    root = Path(cfg['jefi_root'])
    fixture = control(cp,EM.EMsolver,kernel,Mutable.MutableRetardedJefimenko,root,gpu['uuid'])
    dump(out/'NATIVE_CONTROL.json',fixture)
    cp.get_default_memory_pool().free_all_blocks()
    h,dt = cfg['h'],cfg['local_dt']
    tf = cfg['TF']
    steps = study['local_advances']
    max_final = study['last_finalized_index']
    xyz,normal,patch = geometry['xyz'],geometry['normal'],geometry['patch']
    ns = len(xyz)
    surface_meta = {'case_id':cfg['case_id'],'source5_spec':cfg['source5_spec'],
                    'external_analytic_input_without_teacher_arrays':True}
    # The native container holds these shapes. The solver receives analytic
    # incident arrays per call; placeholders never enter the field equations.
    zeros = lambda n: np.broadcast_to(np.zeros((1,1,n)),(steps,ns,n))
    case = Case.SurfaceCase(out/'SYNTHETIC_ANALYTIC_CASE',np.arange(steps)*dt,
             zeros(6),zeros(4),xyz,normal,np.repeat(np.arange(6),np.diff(geometry['face_offsets'])),
             geometry['area'],geometry['face_shapes'],geometry['face_offsets'],surface_meta)
    geom = Case.build_local_geometry(case,pml_cells=cfg['pml_cells'],guard_cells=cfg['guard_cells'])
    diag = Case.validate_geometry(case,geom)
    if list(geom.shape)!=study['local_shape'] or not np.isclose(geom.spacing,h,rtol=0,atol=1e-15):
        raise QualityFailure('Actual local geometry differs from certified window')
    options = Solver.SolverConfig(cfl=cfg['cfl'])
    local = Streaming.StreamingLocalFDTD(host_pkg,case,geom,options)
    if not math.isclose(local.dt,dt,rel_tol=0,abs_tol=2e-15):
        raise QualityFailure('Actual local time step changed')
    dump(out/'ACTUAL_LOCAL_GEOMETRY.json',{'geometry':diag,'solver_options':vars(options),'actual_dt':local.dt})
    mapper = Mapping.SurfaceSourceMapper(case.area_weight,case.face_shapes,case.face_offsets,
                                        cfg['source5_spec'],case.normal)
    index = boundary_indices(cfg['source5_spec'],geometry)
    index_gpu = cp.asarray(index)
    state = allocate(EM.EMsolver,cfg['source5_spec'],obs,dt/tf,study['fine_history_slots'])
    runtime_resources(cp)
    dump(out/'NUMERICAL_STARTED.json',{'identity':key,'case_id':cfg['case_id']})
    pulse = PlanePulse(cfg)
    s0,s1 = study['surface_steps']
    f0,f1 = study['scatter_steps']
    kept_surface = []
    previous = None
    peak_fields = 0.
    max_tangent = 0.
    max_alignment = 0.
    max_map = np.zeros(4)
    samples = []
    minimum = {'GPU_free_GiB':math.inf,'host_available_GiB':math.inf,'sampled_peak_CuPy_pool_GiB':0.}

    def guard():
        a = runtime_resources(cp)
        for k in ('GPU_free_GiB','host_available_GiB'):
            minimum[k] = min(minimum[k],a[k])
        minimum['sampled_peak_CuPy_pool_GiB'] = max(minimum['sampled_peak_CuPy_pool_GiB'],a['CuPy_pool_reserved_GiB'])
        elapsed = time.monotonic()-start
        if not samples or elapsed-samples[-1]['elapsed_s']>=10:
            samples.append({'elapsed_s':elapsed,**a})
            dump(out/'RESOURCES.json',samples)

    with (out/'SURFACE_SOURCE_AUDIT.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['finalized_index','time','incident_all_surface_sha256','sigma_K_all_surface_sha256',
                         'max_K_normal_abs','abs_Q_mapping_defect','abs_Jx_mapping_defect',
                         'abs_Jy_mapping_defect','abs_Jz_mapping_defect'])
        inc_sha = None
        for n,t in enumerate(case.times):
            guard()
            inc = pulse.fields(xyz,t)
            if inc.shape!=(ns,6) or not np.isfinite(inc).all():
                raise QualityFailure('Missing whole-surface analytic incident')
            prev_half = None if n==0 else local.prev_Khalf[patch].copy()
            prev_inc = None if n==0 else local.prev_inc[patch].copy()
            prev_sigma = None if n==0 else local.prev_sigma[patch].copy()
            emitted = local.advance(n,inc)
            if n==0:
                if emitted is not None:
                    raise QualityFailure('Unexpected first-step sigma/K')
            else:
                j = n-1
                if (emitted is None or emitted.index!=j or
                        abs(emitted.time-case.times[j])>2e-14 or emitted.sigmaK.shape!=(ns,4)):
                    raise QualityFailure('Unexpected native sigma/K emission steps or shape')
                sig = emitted.sigmaK
                cur,row = mapped_boundary(mapper,sig,index,j)
                peak_fields = max(peak_fields,float(np.max(abs(sig))))
                normal_K = float(np.max(abs(np.sum(sig[:,1:]*normal,axis=1))))
                if normal_K>1e-13+1e-12*peak_fields:
                    raise QualityFailure('Surface K tangency failed')
                max_tangent = max(max_tangent,normal_K)
                predicted = np.cross(normal[patch],prev_inc[:,3:])+.5*(prev_half+local.prev_Khalf[patch])
                alignerr = max(np.max(abs(sig[patch,1:]-predicted)),np.max(abs(sig[patch,0]-prev_sigma)))
                if not np.isfinite(alignerr) or alignerr>1e-12:
                    raise QualityFailure('Native half-step averaging or sigma sampling changed')
                max_alignment = max(max_alignment,float(alignerr))
                if j==0:
                    if np.any(cur!=0):
                        raise QualityFailure('Initial surface history is not zero')
                else:
                    store_interval(cp,state,j,previous,cur,index_gpu)
                previous = cur
                max_map = np.maximum(max_map,row['abs_Q_J_integral_difference'])
                writer.writerow([j,emitted.time,inc_sha,array_sha(sig),normal_K,*row['abs_Q_J_integral_difference']])
                if s0<=j<=s1:
                    kept_surface.append(sig[patch].copy())
            inc_sha = array_sha(inc)
            d = local.diagnostics()
            if not np.isfinite([d['max_boundary_relative_residual'],d['max_abs_field']]).all() or d['max_boundary_relative_residual']>1e-8:
                raise QualityFailure('Native local boundary or finite-field quality failed')
            if n%20==0 or n==steps-1:
                stream.flush()
                print('P55BG local advance',n+1,'/',steps,'surface nodes',ns,flush=True)
    if j!=max_final or len(kept_surface)!=s1-s0+1 or study['max_native_read_slot']>=state.len_time_snapshots:
        raise QualityFailure('Finalized source and query coverage changed')
    cp.cuda.Stream.null.synchronize()
    local_wall = time.monotonic()-start
    values = []
    for n in range(f0,f1+1):
        guard()
        field = native_query(cp,kernel,state,n*tf)
        if field.shape!=(len(points),6) or not np.isfinite(field).all():
            raise QualityFailure('Nonfinite or incomplete native scattered sample')
        values.append(field)
        if (n-f0)%20==0 or n==f1:
            print('P55BG scatter frame',n-f0+1,'/',f1-f0+1,flush=True)
    if np.linalg.norm(values)<1e-8:
        raise QualityFailure('Scattered waveform stayed zero')
    surface_times = np.arange(s0,s1+1)*dt
    scatter_times = np.arange(f0,f1+1)*dt
    plane = xyz[patch]
    inc = pulse.fields(plane,surface_times)
    sigma_and_K_i = np.concatenate((np.sum(inc[...,:3]*normal[patch],axis=-1)[...,None],
                                    np.cross(normal[patch],inc[...,3:])),axis=-1)
    fields = {'surface_times':surface_times,'surface_points':plane,'sigma_K':np.asarray(kept_surface),
              'sigma_K_exact':pulse.exact_surface(plane,normal[patch],surface_times),'sigma_K_incident':sigma_and_K_i,
              'scatter_times':scatter_times,'scatter_points':points,'scattered':np.asarray(values),
              'scattered_exact':pulse.fields(points,scatter_times,True)}
    save_npz(out/'B1_OBLIQUE_FIELDS.npz',**fields)
    evidence = {'local':local.diagnostics(),'whole_surface_nodes_per_advance':ns,'surface_finalized_frames':j+1,
                'boundary_source_cells':len(index),'max_abs_K_normal':max_tangent,
                'native_timestamp_and_alignment_max_abs':max_alignment,
                'mapper_max_abs_Q_and_J_integral_defects':max_map,'original_TF':tf,
                'max_certified_read_slot':study['max_native_read_slot'],'stored_history_slots':state.len_time_snapshots,
                'setup_and_local_wall_s':local_wall,'scatter_and_field_output_wall_s':time.monotonic()-start-local_wall,
                'sampled_runtime':minimum,'new_large_disk_history_files':0,'original_native_control':fixture}
    return analyses(out,cfg,study,fields,evidence)
