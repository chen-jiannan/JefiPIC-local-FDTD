from __future__ import annotations
import os,sys,types
from pathlib import Path
import numpy as np
from .helpers import ensure_jefipic

class MultiObservationJefimenko:
    """Stateful source-history evaluator with linear factor refinement."""
    def __init__(self,source_spec,obs_specs,coarse_dt,factor,jefipic_root,gpu_id=0,history_coarse=256):
        os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu_id)
        ensure_jefipic(jefipic_root)
        try: __import__("ray")
        except Exception: sys.modules.setdefault("ray",types.ModuleType("ray"))
        import cupy as cp
        from EMsolver.solver import EMsolver
        self.cp=cp; self.factor=int(factor); self.coarse_dt=float(coarse_dt); self.dt=self.coarse_dt/self.factor
        self.source_spec=source_spec; self.obs_specs=obs_specs
        sx,sy,sz=map(int,source_spec["shape"]); sdx,sdy,sdz=map(float,source_spec["spacing"]); slx,sly,slz=map(float,source_spec["left_boundary"])
        self.source_shape=(sx,sy,sz)
        self.history_len=max(32,int(history_coarse)*self.factor+8)
        self.solvers=[]
        for obs in obs_specs:
            ox,oy,oz=map(int,obs["shape"]); odx,ody,odz=map(float,obs["spacing"]); olx,oly,olz=map(float,obs["left_boundary"])
            self.solvers.append(EMsolver(self.history_len,ox,oy,oz,sx,sy,sz,
                odx,ody,odz,olx,oly,olz,sdx,sdy,sdz,slx,sly,slz,self.dt,1.0,1.0,0))
        self.prev_rho=None; self.prev_J=None; self.coarse_index=0; self.fine_ticks=0

    def _push(self,rho,J):
        cp=self.cp; rr=cp.asarray(np.asarray(rho,float).reshape(-1)); jj=cp.asarray(np.asarray(J,float).reshape(-1,3))
        for s in self.solvers: s.Jefimenko_solver(rr,jj[:,0],jj[:,1],jj[:,2])
        self.fine_ticks+=1

    def acquire_blocks(self):
        cp=self.cp; out=[]
        for s in self.solvers:
            vals=[cp.asnumpy(v).reshape(-1) for v in s.acquire_EB_field()]
            out.append(np.stack(vals,axis=-1))
        return out

    def initialize(self,rho,J):
        self.prev_rho=np.asarray(rho,float).copy(); self.prev_J=np.asarray(J,float).copy()
        self._push(self.prev_rho,self.prev_J)
        return self.acquire_blocks()

    def advance(self,rho,J):
        cur_rho=np.asarray(rho,float); cur_J=np.asarray(J,float)
        if self.prev_rho is None: return self.initialize(cur_rho,cur_J)
        for r in range(1,self.factor+1):
            a=r/float(self.factor)
            self._push((1-a)*self.prev_rho+a*cur_rho,(1-a)*self.prev_J+a*cur_J)
        self.prev_rho=cur_rho.copy(); self.prev_J=cur_J.copy(); self.coarse_index+=1
        return self.acquire_blocks()

class MutableRetardedJefimenko:
    """Surface-source -> particle-grid evaluator with one-coarse-step provisional interval.

    At coarse step n the local solver has finalized surface source n-1, but source n
    is not yet available.  We:
      1) correct the previous provisional fine interval using the newly finalized endpoint;
      2) append a hold-provisional interval to observation time n;
      3) acquire the particle-grid scattered field.

    This is physically valid only when current-interval surface sources cannot reach
    the particle grid within one coarse step.  Gate7B audits that geometry explicitly.
    """
    def __init__(self,source_spec,obs_spec,coarse_dt,factor,jefipic_root,gpu_id=0,history_coarse=256):
        os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu_id); ensure_jefipic(jefipic_root)
        try: __import__("ray")
        except Exception: sys.modules.setdefault("ray",types.ModuleType("ray"))
        import cupy as cp
        from EMsolver.solver import EMsolver
        self.cp=cp; self.factor=int(factor); self.coarse_dt=float(coarse_dt); self.dt=self.coarse_dt/self.factor
        sx,sy,sz=map(int,source_spec["shape"]); sdx,sdy,sdz=map(float,source_spec["spacing"]); slx,sly,slz=map(float,source_spec["left_boundary"])
        ox,oy,oz=map(int,obs_spec["shape"]); odx,ody,odz=map(float,obs_spec["spacing"]); olx,oly,olz=map(float,obs_spec["left_boundary"])
        self.shape=(sx,sy,sz); self.history_len=max(32,int(history_coarse)*self.factor+8)
        self.solver=EMsolver(self.history_len,ox,oy,oz,sx,sy,sz,odx,ody,odz,olx,oly,olz,sdx,sdy,sdz,slx,sly,slz,self.dt,1.0,1.0,0)
        self.prev_final_rho=np.zeros(self.shape,float); self.prev_final_J=np.zeros(self.shape+(3,),float)
        self.last_interval_ticks=[]; self.fine_tick=0
        self._push(self.prev_final_rho,self.prev_final_J)
        self.initial_field=self._acquire()

    def _push(self,rho,J):
        cp=self.cp; rr=cp.asarray(np.asarray(rho,float).reshape(-1)); jj=cp.asarray(np.asarray(J,float).reshape(-1,3))
        self.solver.Jefimenko_solver(rr,jj[:,0],jj[:,1],jj[:,2]); self.fine_tick+=1

    def _acquire(self):
        cp=self.cp; vals=[cp.asnumpy(v).reshape(-1) for v in self.solver.acquire_EB_field()]
        return np.stack(vals,axis=-1)

    def _overwrite_tick(self,absolute_tick,rho,J):
        cp=self.cp; idx=int(absolute_tick)%self.history_len
        rr=cp.asarray(np.asarray(rho,float).reshape(-1)); jj=cp.asarray(np.asarray(J,float).reshape(-1,3))
        self.solver.rho_GPU[idx]=rr; self.solver.Jx_GPU[idx]=jj[:,0]; self.solver.Jy_GPU[idx]=jj[:,1]; self.solver.Jz_GPU[idx]=jj[:,2]

    def advance_with_finalized(self,final_rho,final_J):
        cur=np.asarray(final_rho,float); curJ=np.asarray(final_J,float)
        # Correct the interval that was provisional on the previous coarse step.
        if self.last_interval_ticks:
            for r,tick in enumerate(self.last_interval_ticks,1):
                a=r/float(self.factor)
                self._overwrite_tick(tick,(1-a)*self.prev_final_rho+a*cur,(1-a)*self.prev_final_J+a*curJ)
        self.prev_final_rho=cur.copy(); self.prev_final_J=curJ.copy()
        # New provisional hold interval. It will be corrected next step.
        ticks=[]
        for _ in range(self.factor):
            tick=self.fine_tick
            self._push(self.prev_final_rho,self.prev_final_J); ticks.append(tick)
        self.last_interval_ticks=ticks
        return self._acquire()

    def advance_without_new_finalized(self):
        ticks=[]
        for _ in range(self.factor):
            tick=self.fine_tick
            self._push(self.prev_final_rho,self.prev_final_J); ticks.append(tick)
        self.last_interval_ticks=ticks
        return self._acquire()
