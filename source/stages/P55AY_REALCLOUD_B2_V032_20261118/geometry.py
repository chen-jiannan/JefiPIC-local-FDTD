"""Mirror-compatible real-cloud B2 geometry; original A positions never moved."""
import numpy as np
from common import *

def make_case():
 import legacy_analytic_case as A
 from jefipic_local_fdtd.case import SurfaceCase,build_local_geometry,validate_geometry
 p=read(HERE/'CONTRACT.json')['physics'];A.BOUNDS=np.array(p['bounds']);A.PLANE=p['plane'];A.CASE_ID=read(HERE/'CONTRACT.json')['case_id']
 axes=np.array([.494,.510,.526]);yy,zz=np.meshgrid(axes,axes,indexing='ij');patch=np.column_stack((np.full(9,.61),yy.ravel(),zz.ravel()))
 A.obs_spec=lambda kind:(None,patch)
 return A.make_surface(p['local_h'],p['coarse_dt'],p['steps'],SurfaceCase,build_local_geometry,validate_geometry)

def source_box(cfg):
 p=cfg['physics'];lo=np.array(p['crop_global_start'])*p['source_h']-np.array(p['native_embedded_shift'])
 return lo,lo+np.array(p['crop_shape'])*p['source_h']

def distance_box(points,lo,hi):
 return np.linalg.norm(np.maximum(np.maximum(lo-points,points-hi),0.),axis=1)

def certify(cfg,x,v,points,patch):
 from motion import state
 p=cfg['physics'];last=state(x,v,624*p['dt'],p['tau'])[0];start=np.array(p['crop_global_start']);n=np.array(p['crop_shape']);h=p['source_h'];shift=np.array(p['native_embedded_shift'])
 for xx in (x,last):
  ii=np.floor((xx+shift)/h-.5).astype(int)
  if np.any(ii<start) or np.any(ii+1>=start+n):raise QualityFailure('Full cloud CIC support leaves original fixed global crop')
 lo,hi=source_box(cfg)
 if hi[0]>=p['plane']:raise QualityFailure('Source crop overlaps PEC')
 bounds=np.array(p['bounds']);margin=2*np.sqrt(3)*p['local_h']
 def bound(obs):
  paths=[bounds[1]-hi[0]+bounds[1]-np.max(obs[:,0])]
  for axis in (1,2):
   paths.extend([lo[axis]-bounds[2*axis]+np.min(obs[:,axis])-bounds[2*axis],bounds[2*axis+1]-hi[axis]+bounds[2*axis+1]-np.max(obs[:,axis])])
  return float(min(paths)-margin)
 a,b=bound(points),bound(patch)
 if a<=p['field_window'][1] or b<=p['surface_window'][1]:raise QualityFailure('Finite box/image reference early window not safe')
 seg=last-x;ss=np.sum(seg*seg,axis=1);minimum=1e300
 for point in points:
  alpha=np.divide(np.sum((point-x)*seg,axis=1),ss,out=np.zeros_like(ss),where=ss>0);alpha=np.clip(alpha,0,1)
  minimum=min(minimum,float(np.min(np.linalg.norm(point-x-alpha[:,None]*seg,axis=1))))
 if minimum-2*np.sqrt(3)*h<=2*p['dt']:raise QualityFailure('Nonzero source/query stencil causal margin not certified')
 return {'all200000_per_species':True,'source_h':h,'source_box_lower':lo.tolist(),'source_box_upper':hi.tolist(),
  'no_source_PEC_overlap':True,'minimum_source_crop_front_gap':float(p['plane']-hi[0]),
  'nonfront_influence_lower_bound_observers':a,'nonfront_influence_lower_bound_patch':b,'source_grid_fixed_global_indices':True,
  'field_window':p['field_window'],'surface_window':p['surface_window'],'guard_margin':margin,
  'minimum_particle_observer_segment_distance':minimum,'nonzero_source_stencil_online_margin_certified':True,
  'meaning':'central early finite-box comparison to infinite-plane images only; not edge/late-time certification'}

def observation_spec(points):
 lo=points.min(0);spec={'shape':(3,3,3),'spacing':(.02,)*3,'left_boundary':tuple(lo-.01)}
 axes=[spec['left_boundary'][k]+(np.arange(3)+.5)*.02 for k in range(3)]
 actual=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
 if np.max(abs(actual-points))>2e-14:raise ExistingEvidence('Frozen scattered sampler points differ from retained A')
 return spec
