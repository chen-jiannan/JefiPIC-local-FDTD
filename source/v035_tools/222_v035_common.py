#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import importlib.util, json, math, sys
import numpy as np

def load_module(path, name):
    path=Path(path).resolve()
    spec=importlib.util.spec_from_file_location(name,str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m

def json_safe(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,Path): return str(x)
    if isinstance(x,dict): return {str(k):json_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,set)): return [json_safe(v) for v in x]
    return x

def write_json(path,obj):
    Path(path).write_text(json.dumps(json_safe(obj),indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def positions_from_pic_device(pic,cp,norm,left,attr):
    ans=[]
    for s in range(2):
        a=cp.asnumpy(getattr(pic,attr)[s])
        ans.append(norm.x_to_norm(a)+np.asarray(left,float)[None,:])
    return ans

def prescribed_positions(W,x0,vt,t,tau):
    xe,_,_=W.prescribed_electron_state(x0,vt,t,tau)
    return [xe,np.asarray(x0,float)]

def field_norms(a):
    x=np.asarray(a,float)
    if x.size==0:
        return {'E_l2':0.0,'B_l2':0.0,'all6_l2':0.0,'peak_abs':0.0}
    return {
        'E_l2':float(np.linalg.norm(x[...,:3].ravel())),
        'B_l2':float(np.linalg.norm(x[...,3:].ravel())),
        'all6_l2':float(np.linalg.norm(x.ravel())),
        'peak_abs':float(np.max(np.abs(x))),
    }

def sigmaK_norms(a):
    x=np.asarray(a,float)
    if x.size==0:
        return {'sigma_l2':0.0,'K_l2':0.0,'all4_l2':0.0,'peak_abs':0.0}
    return {
        'sigma_l2':float(np.linalg.norm(x[...,0].ravel())),
        'K_l2':float(np.linalg.norm(x[...,1:4].ravel())),
        'all4_l2':float(np.linalg.norm(x.ravel())),
        'peak_abs':float(np.max(np.abs(x))),
    }

def first_onset(vals, rel=1e-10, abs_floor=1e-18):
    a=np.asarray(vals,float)
    if len(a)==0:
        return None
    peak=float(np.max(a))
    th=max(float(abs_floor),float(rel)*peak)
    ids=np.flatnonzero(a>th)
    return int(ids[0]) if len(ids) else None

def deterministic_flat_indices(n,count):
    n=int(n); count=min(int(count),n)
    if count<=0: return np.zeros(0,dtype=np.int64)
    return np.unique(np.linspace(0,n-1,count,dtype=np.int64))

def mapper_diagnostics(mapper,case,sigmaK):
    raw=np.asarray(sigmaK,float)
    n=np.asarray(case.normal,float)
    Kraw=np.asarray(raw[:,1:4],float)
    raw_leak_num=float(np.max(np.abs(np.sum(Kraw*n,axis=1)))) if len(Kraw) else 0.0
    raw_k_peak=max(float(np.max(np.linalg.norm(Kraw,axis=1))) if len(Kraw) else 0.0,1e-300)
    y=mapper.tangent_project(raw)
    rho,J=mapper.map_one(raw)
    aw=np.asarray(case.area_weight,float); vol=float(mapper.volume)
    sigma=np.asarray(y[:,0],float); K=np.asarray(y[:,1:4],float)
    qsurf=float(np.sum(aw*sigma)); qgrid=float(np.sum(rho)*vol)
    Isurf=np.sum(aw[:,None]*K,axis=0); Igrid=np.sum(J,axis=(0,1,2))*vol
    qscale=max(float(np.sum(aw*np.abs(sigma))),1e-300)
    iscale=max(float(np.sum(aw*np.linalg.norm(K,axis=1))),1e-300)
    return rho,J,{
        'charge_integral_defect_norm':abs(qgrid-qsurf)/qscale,
        'current_integral_defect_norm':float(np.linalg.norm(Igrid-Isurf))/iscale,
        'K_normal_leakage_rel':raw_leak_num/raw_k_peak,
        'mapped_rho_peak':float(np.max(np.abs(rho))) if rho.size else 0.0,
        'mapped_J_peak':float(np.max(np.abs(J))) if J.size else 0.0,
    }

class ContinuityAudit:
    def __init__(self,tol=5e-10,history_tol=1e-10,roundoff_factor=64.0):
        self.tol=float(tol); self.history_tol=float(history_tol)
        self.roundoff_factor=float(roundoff_factor)
        self.eps=float(np.finfo(np.float64).eps)
        self.samples=0; self.worst_gate=0.0; self.worst_hist=0.0; self.worst_alg=0.0
    def update(self,diag):
        if diag is None:
            raise ValueError('continuity diagnostic missing')
        signal=float(diag['direct_drho_dt_peak'])+float(diag['divJ_peak'])
        roundoff=self.roundoff_factor*self.eps*float(diag['rho_pair_abs_rate_scale'])
        allowed=self.tol*signal+roundoff
        ratio=float(diag['algebraic_linf_abs'])/max(allowed,1e-300)
        self.worst_gate=max(self.worst_gate,ratio)
        self.worst_hist=max(self.worst_hist,float(diag['history_defect_rel_to_deposition_rate']))
        self.worst_alg=max(self.worst_alg,float(diag['algebraic_normalized_linf']))
        self.samples+=1
        return ratio
    def report(self):
        return {
            'samples':self.samples,
            'worst_algebraic_relative':self.worst_alg,
            'worst_mixed_gate_ratio':self.worst_gate,
            'worst_history_defect_rel_to_deposition_rate':self.worst_hist,
            'exact_CIC_face_continuity_pass':bool(self.worst_gate<=1.0),
            'rho_history_roundoff_consistency_pass':bool(self.worst_hist<=self.history_tol),
        }

def store_all(solvers,tick,rho,jx,jy,jz):
    for s in solvers:
        s.store_tick(int(tick),rho,jx,jy,jz)

def evaluate_all(solvers,tick,rho,jx,jy,jz):
    ans=[]
    for s in solvers:
        ans.append(s.acquire_numpy(s.evaluate_at_tick(int(tick),rho,jx,jy,jz)))
    return ans

def split_and_deposit(CC,cp,solvers,pprev,pcurr,qcharges,crop,dtf,F,start_tick,
                      prev_rho,audit):
    rho=jx=jy=jz=None
    for r in range(1,int(F)+1):
        aa=(r-1)/float(F); bb=r/float(F)
        pa=[(1-aa)*x+aa*y for x,y in zip(pprev,pcurr)]
        pb=[(1-bb)*x+bb*y for x,y in zip(pprev,pcurr)]
        tick=int(start_tick)+r
        rho,jx,jy,jz,diag=CC.deposit_step_gpu(
            cp,pa,pb,qcharges,crop,dtf,continuity_prev_rho=prev_rho)
        prev_rho=rho
        store_all(solvers,tick,rho,jx,jy,jz)
        audit.update(diag)
    return rho,jx,jy,jz,prev_rho

def compare_pair_simple(a,b):
    x=np.asarray(a,float); y=np.asarray(b,float)
    if x.shape!=y.shape:
        raise ValueError('shape mismatch %r %r'%(x.shape,y.shape))
    d=x-y
    rn=float(np.linalg.norm(y.ravel()))
    return {
        'max_abs':float(np.max(np.abs(d))) if d.size else 0.0,
        'rel_l2':float(np.linalg.norm(d.ravel())/max(rn,1e-300)),
        'corr':float(np.corrcoef(x.ravel(),y.ravel())[0,1]) if x.size>1 and np.std(x)>0 and np.std(y)>0 else None,
    }
