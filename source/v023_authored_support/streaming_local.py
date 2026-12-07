from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import importlib
import numpy as np

@dataclass
class EmittedSample:
    index:int
    time:float
    sigmaK:np.ndarray

class StreamingLocalFDTD:
    """Stateful one-step local scattered-field FDTD.

    This preserves the already-certified offline convention exactly:
      sigma(t_n): available from E after step n
      K(t_n): n x B_total, with B aligned to integer E-time using
              0.5*(B_half[n] + B_half[n+1])

    Therefore finalized sigma/K sample n is emitted when step n+1 has completed.
    No future INCIDENT sample is read.  There is one coarse-step output latency.
    """
    def __init__(self,host_pkg:Path,case,geom,solver_cfg=None):
        self.host_pkg=Path(host_pkg).resolve()
        s3=importlib.import_module("jefipic_local_fdtd.solver3d")
        self.s3=s3
        self.case=case; self.geom=geom
        self.cfg=solver_cfg if solver_cfg is not None else s3.SolverConfig()
        self.core=s3._load_fdtd_core(self.host_pkg/"vendor"/"fdtd_core.py")
        nx,ny,nz=geom.shape; h=geom.spacing
        self.dt=self.cfg.cfl/np.sqrt(3.0/h**2)
        if abs(self.dt-case.dt)>2e-10*max(1.0,abs(case.dt)):
            raise ValueError(f"streaming dt {self.dt} != case dt {case.dt}")
        self.fields,self.psi=s3.alloc_state(nx,ny,nz)
        self.Ex,self.Ey,self.Ez,self.Bx,self.By,self.Bz=self.fields
        self.masks=s3.corrected_pec_masks(nx,ny,nz,geom.surface_indices)
        self.coeff=s3._coeffs(self.core,nx,ny,nz,h,self.dt,geom.pml_cells,self.cfg)
        self.jx=np.zeros_like(self.Ex); self.jy=np.zeros_like(self.Ey); self.jz=np.zeros_like(self.Ez)
        self.prev_sigma=None; self.prev_Khalf=None; self.prev_inc=None
        self.prev_index=None; self.prev_time=None; self.steps=0
        self.max_boundary_residual=0.0; self.max_field=0.0

    def advance(self,index,incident_EB):
        if int(index)!=self.steps: raise ValueError(f"expected step {self.steps}, got {index}")
        inc=np.asarray(incident_EB,dtype=np.float64)
        if inc.shape!=(self.case.N,6): raise ValueError(f"incident shape {inc.shape}")

        s=self.s3
        self.core._yee_step_numba(
            self.Ex,self.Ey,self.Ez,self.Bx,self.By,self.Bz,
            self.jx,self.jy,self.jz,*self.coeff,*self.psi,
            self.masks["Ex"],self.masks["Ey"],self.masks["Ez"],
            self.masks["Bx"],self.masks["By"],self.masks["Bz"],
            self.dt,self.geom.spacing,self.geom.spacing,self.geom.spacing
        )
        s.apply_scattered_pec_boundary(
            self.Ex,self.Ey,self.Ez,self.case,inc[:,:3],self.geom.surface_indices
        )
        br=s._boundary_residual(
            self.Ex,self.Ey,self.Ez,self.case,inc[:,:3],self.geom.surface_indices
        )
        self.max_boundary_residual=max(self.max_boundary_residual,float(br))
        sigma_s=s._sample_sigma_scat(self.Ex,self.Ey,self.Ez,self.case,self.geom.surface_indices)
        sigma=np.sum(inc[:,:3]*self.case.normal,axis=-1)+sigma_s
        Khalf=s._sample_K_scat(self.Bx,self.By,self.Bz,self.case,self.geom.surface_indices)

        self.max_field=max(self.max_field,
            float(np.max(np.abs(self.Ex))),float(np.max(np.abs(self.Ey))),float(np.max(np.abs(self.Ez))),
            float(np.max(np.abs(self.Bx))),float(np.max(np.abs(self.By))),float(np.max(np.abs(self.Bz))))

        emitted=None
        if self.prev_Khalf is not None:
            Kinc=np.cross(self.case.normal,self.prev_inc[:,3:6])
            K=Kinc+0.5*(self.prev_Khalf+Khalf)
            emitted=EmittedSample(
                self.prev_index,self.prev_time,
                np.concatenate([self.prev_sigma[:,None],K],axis=-1)
            )

        self.prev_sigma=sigma; self.prev_Khalf=Khalf; self.prev_inc=inc.copy()
        self.prev_index=int(index); self.prev_time=float(self.case.times[index])
        self.steps+=1
        return emitted

    def diagnostics(self):
        return {
          "steps_advanced":self.steps,
          "emission_latency_coarse_steps":1,
          "direct_incident_lookahead_steps":0,
          "max_boundary_relative_residual":self.max_boundary_residual,
          "max_abs_field":self.max_field,
        }
