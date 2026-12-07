#!/usr/bin/env python3
"""Read-only live CIC observation-node occupancy auditor for V036.

NO production field computation is skipped. All particles and all 6 components
are processed by the original PIC `find_EM` and `proceed_one_step` kernels.
This module only identifies nodes *at the actual current PIC positions* and
verifies a diagnostically masked copy yields bitwise-identical particle fields.
"""
from __future__ import annotations
import csv, json, math, time
from pathlib import Path
import numpy as np
from numba import cuda

@cuda.jit
def _mark_find_em_cic_reads(pos, n_particles,
                            nx, ny, nz, dx, dy, dz,
                            lx, ly, lz, rx, ry, rz,
                            read_mask, bad_count):
    """Mirror the exact frozen CUDA find_EM(field_order=1) branch.

    Strict open-domain bounds; same half-cell offset, floor, eight corners,
    in-domain test, weight multiplication order and weight!=0 guard.
    """
    particle=cuda.grid(1)
    if particle>=n_particles:return
    px=pos[particle,0];py=pos[particle,1];pz=pos[particle,2]
    if not (lx < px < rx and ly < py < ry and lz < pz < rz):
        cuda.atomic.add(bad_count,0,1)
        return
    xn=(px-lx)/dx-0.5
    yn=(py-ly)/dy-0.5
    zn=(pz-lz)/dz-0.5
    bi=int(math.floor(xn));bj=int(math.floor(yn));bk=int(math.floor(zn))
    wx=xn-bi;wy=yn-bj;wz=zn-bk
    for di in range(2):
        for dj in range(2):
            for dk in range(2):
                i=bi+di;j=bj+dj;k=bk+dk
                if 0<=i<nx and 0<=j<ny and 0<=k<nz:
                    a=(1.0-wx) if di==0 else wx
                    b=(1.0-wy) if dj==0 else wy
                    c=(1.0-wz) if dk==0 else wz
                    weight=(a*b)*c
                    if weight!=0.0:
                        cuda.atomic.max(read_mask,(i*ny+j)*nz+k,1)

def cpu_find_em_nodes(positions,shape,spacing,left, *, reject_bad=True):
    """Independent NumPy implementation of frozen CIC read set.

    This is an audit, NOT a replacement for the GPU production interpolation.
    Exact nonzero CIC weights only, using both species without subsampling.
    """
    pos=np.asarray(positions)
    if pos.ndim!=2 or pos.shape[1]!=3:
        raise ValueError('expected one complete species position array (N,3)')
    if pos.dtype.kind!='f' or not np.isfinite(pos).all():
        raise RuntimeError('bad/nonfinite PIC positions: cannot classify nodes as unused')
    sh=np.asarray(shape,int)
    ds=np.asarray(spacing,float)
    lo=np.asarray(left,float)
    hi=lo+sh*ds
    if sh.shape!=(3,) or (sh<=0).any() or (ds<=0).any():
        raise ValueError('invalid PIC grid')
    outside=np.any((pos<=lo)|(pos>=hi),axis=1)
    if reject_bad and outside.any():
        raise RuntimeError(f'{int(outside.sum())} particle positions outside strict find_EM domain')
    active=pos[~outside]
    read=np.zeros(int(np.prod(sh)),dtype=np.bool_)
    if len(active)==0:
        return read.reshape(tuple(sh)),dict(count=len(pos),outside=int(outside.sum()),zero_corner_particles=0)
    norm=(active-lo[None,:])/ds[None,:]-0.5
    ijk=np.floor(norm).astype(np.int64)
    frac=norm-ijk
    touched=np.zeros(len(active),dtype=np.int32)
    for di in (0,1):
        for dj in (0,1):
            for dk in (0,1):
                off=np.array([di,dj,dk],np.int64)
                idx=ijk+off
                good=np.all((idx>=0)&(idx<sh),axis=1)
                wx=(1.0-frac[:,0]) if di==0 else frac[:,0]
                wy=(1.0-frac[:,1]) if dj==0 else frac[:,1]
                wz=(1.0-frac[:,2]) if dk==0 else frac[:,2]
                # Explicit grouping matches production CUDA ((wx*wy)*wz).
                good &= ((wx*wy)*wz)!=0.0
                ids=idx[good]
                if len(ids):
                    lin=(ids[:,0]*sh[1]+ids[:,1])*sh[2]+ids[:,2]
                    read[lin]=True
                    touched[good]+=1
    if np.any(touched==0):
        raise RuntimeError('PIC particle with no valid CIC field node; refuse sparse classification')
    return read.reshape(tuple(sh)), {
        'count':int(len(pos)),
        'outside':int(outside.sum()),
        'zero_corner_particles':int(np.count_nonzero(touched==0)),
        'maximum_nodes_one_particle':int(touched.max()),
        'minimum_nodes_one_particle':int(touched.min()),
    }

def union_cpu_species(positions,shape,spacing,left,expected_count=None):
    """All and only the original species; reject missing species/particle rows."""
    keys=set(positions.keys())
    if keys!={0,1}:
        raise RuntimeError(f'expected both frozen PIC species 0 and 1, got {sorted(keys)}')
    total=np.zeros(tuple(shape),dtype=np.bool_)
    info=[]
    for k in (0,1):
        local,counts=cpu_find_em_nodes(positions[k],shape,spacing,left)
        if expected_count is not None and counts['count']!=int(expected_count):
            raise RuntimeError(f'species {k}: particle count changed: '
                               f'{counts["count"]} != {expected_count}')
        total|=local
        info.append({'species':k,**counts,'unique_nodes':int(local.sum())})
    return total,info

def _frozen_find_em(cp,pic,shape,spacing,fields):
    """Call the REAL unchanged production find_EM for every particle/species."""
    from Particle_transport.cuda_kernels import find_EM
    nx,ny,nz=shape
    dx,dy,dz=spacing
    result={}
    for s in (0,1):
        n=len(pic.pos[s])
        em=cp.zeros((n,6),dtype=cp.float64)
        blocks=(n+pic.threadsperblock-1)//pic.threadsperblock
        find_EM[blocks,pic.threadsperblock](
            n,pic.pos[s],pic.velocity[s],nx,ny,nz,
            *fields,dx,dy,dz,
            pic.masses[s],pic.charges[s],pic.dt,
            pic.left_bound_x,pic.left_bound_y,pic.left_bound_z,
            pic.right_bound_x,pic.right_bound_y,pic.right_bound_z,
            em,1)
        result[s]=em
    cp.cuda.Stream.null.synchronize()
    return result

class LiveCICNodeAudit:
    def __init__(self,cp,expected_per_species,output_dir,
                 *,every=1,check_fields=True):
        if every<1:raise ValueError('audit_every must be >=1')
        self.cp=cp
        self.expected=int(expected_per_species)
        self.out=Path(output_dir);self.out.mkdir(parents=True,exist_ok=True)
        self.every=int(every)
        self.check_fields=bool(check_fields)
        self.rows=[]
        self.scanned_steps=0
        self.failed=False
        self.t0=time.perf_counter()
        self.source_contract='V036 real physical deposit, no source exclusions'

    def observe(self,pic,push_si,step,source_arrays=None):
        if step%self.every:return
        cp=self.cp
        t0=time.perf_counter()
        shape=(int(pic.nx),int(pic.ny),int(pic.nz))
        spacing=(float(pic.dx),float(pic.dy),float(pic.dz))
        left=(float(pic.left_bound_x),float(pic.left_bound_y),float(pic.left_bound_z))
        if shape!=tuple(push_si.shape[:3]) or push_si.shape[-1]!=6:
            raise RuntimeError('push grid/field shape mismatch')
        if not np.isfinite(push_si).all():
            raise FloatingPointError('nonfinite real push E/B field')
        species={s:cp.asnumpy(pic.pos[s]) for s in (0,1)}
        # Prove this diagnostic leaves real PIC state untouched before the
        # original Boris step. No particle is moved or filtered.
        velocities={s:cp.asnumpy(pic.velocity[s]) for s in (0,1)}
        momenta={s:cp.asnumpy(pic.u[s]) for s in (0,1)}
        cpu_mask,infos=union_cpu_species(species,shape,spacing,left,self.expected)
        read=cp.zeros(int(np.prod(shape)),dtype=cp.int32)
        bad=cp.zeros(1,dtype=cp.int32)
        for s in (0,1):
            n=len(pic.pos[s])
            blocks=(n+pic.threadsperblock-1)//pic.threadsperblock
            _mark_find_em_cic_reads[blocks,pic.threadsperblock](
                pic.pos[s],n,*shape,*spacing,*left,
                pic.right_bound_x,pic.right_bound_y,pic.right_bound_z,
                read,bad)
        cp.cuda.Stream.null.synchronize()
        gpu_mask=cp.asnumpy(read).astype(np.bool_).reshape(shape)
        bad_gpu=int(cp.asnumpy(bad)[0])
        mismatch=int(np.count_nonzero(cpu_mask!=gpu_mask))
        if bad_gpu or mismatch:
            self.failed=True
            raise RuntimeError(f'live CIC read-set disagreement: GPU_out_of_bounds={bad_gpu}, '
                               f'CPU_vs_GPU_node_mismatch={mismatch}. Full PIC still intact; '
                               'do NOT activate any sparse calculation.')
        total=int(np.prod(shape));used=int(cpu_mask.sum())
        if used<=0 or used>total:raise RuntimeError('no valid CIC read nodes')
        row={'step':int(step),
             'species0_particles':infos[0]['count'],
             'species1_particles':infos[1]['count'],
             'all_particles_verified':infos[0]['count']+infos[1]['count'],
             'species0_unique_CIC_nodes':infos[0]['unique_nodes'],
             'species1_unique_CIC_nodes':infos[1]['unique_nodes'],
             'union_CIC_nodes':used,'full_push_grid_nodes':total,
             'union_coverage_fraction':used/total,
             'possible_observation_pairs_eliminated_fraction':1-used/total,
             'CPU_GPU_read_mask_disagreement':mismatch,
             'out_of_domain_particles':bad_gpu,
             'production_find_EM_mask_field_bitwise_identical':None,
             'production_find_EM_max_abs_difference':None,
             'actual_field_nonzero_count':int(np.count_nonzero(push_si)),
             'actual_field_nonzero_all6_norm':float(np.linalg.norm(push_si))}
        if source_arrays is not None:
            names=('rho','Jx_face','Jy_face','Jz_face')
            if len(source_arrays)!=4:raise ValueError('exact four source arrays expected')
            for name,src in zip(names,source_arrays):
                row['instant_'+name+'_nonzero']=int(cp.count_nonzero(src).get())
                row['instant_'+name+'_total']=int(src.size)
            # These are ONLY current-tick diagnostics, NOT retarded active supports.
        if self.check_fields:
            fields=[cp.asarray(push_si[...,k]) for k in range(6)]
            masked=[cp.where(read.reshape(shape)!=0,field,0.) for field in fields]
            orig=_frozen_find_em(cp,pic,shape,spacing,fields)
            test=_frozen_find_em(cp,pic,shape,spacing,masked)
            bitwise=all(bool(cp.array_equal(orig[k],test[k])) for k in (0,1))
            max_abs=max(float(cp.max(cp.abs(orig[k]-test[k])).get()) for k in (0,1))
            row['production_find_EM_mask_field_bitwise_identical']=bitwise
            row['production_find_EM_max_abs_difference']=max_abs
            if not bitwise or max_abs!=0.0:
                self.failed=True
                raise RuntimeError('masked field changed frozen production find_EM result; '
                                   'zero nodes may NEVER be omitted')
        state_unchanged=all(
            np.array_equal(cp.asnumpy(pic.pos[k]),species[k])
            and np.array_equal(cp.asnumpy(pic.velocity[k]),velocities[k])
            and np.array_equal(cp.asnumpy(pic.u[k]),momenta[k])
            for k in (0,1))
        row['all_species_PIC_position_velocity_momentum_unchanged']=bool(state_unchanged)
        if not state_unchanged:
            self.failed=True
            raise RuntimeError('diagnostic changed PIC state; stop before Boris')
        row['audit_overhead_seconds']=time.perf_counter()-t0
        self.rows.append(row)
        self.scanned_steps+=1
        if self.scanned_steps==1 or self.scanned_steps%8==0:
            print(f'[V036 CIC read audit] step={step} all_particles='
                  f'{row["all_particles_verified"]} read_nodes={used}/{total} '
                  f'fraction={used/total:.6f} mask_parity={mismatch==0} '
                  f'PIC_field_parity={row["production_find_EM_mask_field_bitwise_identical"]}',
                  flush=True)

    def finish(self):
        if not self.rows or self.failed:
            raise RuntimeError('CIC node audit incomplete or failed')
        out_csv=self.out/'V036_REALTIME_CIC_READ_NODES.csv'
        cols=list(self.rows[0].keys())
        with out_csv.open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=cols)
            writer.writeheader();writer.writerows(self.rows)
        ratios=[r['union_coverage_fraction'] for r in self.rows]
        report={'status':'PASS_READ_ONLY_CIC_NODE_AUDIT',
                'candidate_sparse_online_implementation_enabled':False,
                'source_field_computations_skipped':0,
                'particle_push_computations_skipped':0,
                'local_FDTD_computations_skipped':0,
                'particle_species_count':2,
                'particles_each_species':self.expected,
                'all_particles_present_each_sample':True,
                'field_order':1,
                'only_read_current_actual_GPU_particle_positions':True,
                'only_true_650_history_probe_if_run_long':False,
                'original_find_EM_used_to_verify_full_vs_masked_interpolation':self.check_fields,
                'all_sampled_original_find_EM_bitwise_equal':(
                    all(r['production_find_EM_mask_field_bitwise_identical'] for r in self.rows)
                    if self.check_fields else None),
                'all_species_PIC_state_bitwise_unchanged':all(
                    r['all_species_PIC_position_velocity_momentum_unchanged']
                    for r in self.rows),
                'at_least_one_nonzero_true_push_field_sampled':any(
                    r['actual_field_nonzero_count']>0 for r in self.rows),
                'CPU_and_GPU_independent_CIC_read_sets_equal':True,
                'sample_count':len(self.rows),
                'min_node_coverage_fraction':float(min(ratios)),
                'mean_node_coverage_fraction':float(np.mean(ratios)),
                'max_node_coverage_fraction':float(max(ratios)),
                'max_audit_overhead_seconds':float(max(r['audit_overhead_seconds'] for r in self.rows)),
                'runtime_total_audit_wall_seconds':time.perf_counter()-self.t0,
                'important':'This is a diagnostic occupancy measurement. All production Jefimenko, CPU local FDTD, sigma/K, PIC find_EM and relativistic Boris were run unchanged. '
                            'Even a PASS does not authorize skipping grid fields in production. '
                            'Validate any later sparse observer implementation with real closed-loop A/B.'}
        (self.out/'V036_REALTIME_CIC_AUDIT_REPORT.json').write_text(
            json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        print('[V036 CIC read audit] complete:',out_csv,flush=True)
        return report
