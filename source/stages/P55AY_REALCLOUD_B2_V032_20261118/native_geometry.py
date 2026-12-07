"""Fixed full-global Yee indices; only identically zero exterior support is cropped."""
import numpy as np
from common import *
OFFSETS=((.5,.5,.5),(0.,.5,.5),(.5,0.,.5),(.5,.5,0.))

def shapes(cfg):
 n=tuple(cfg['physics']['crop_shape'])
 return [n,(n[0]+1,n[1],n[2]),(n[0],n[1]+1,n[2]),(n[0],n[1],n[2]+1)]

def slices(cfg,axis=None):
 start=cfg['physics']['crop_global_start'];n=cfg['physics']['crop_shape']
 return tuple(slice(s,s+k+int(axis==a)) for a,(s,k) in enumerate(zip(start,n)))

def outside_zero(a,sl):
 # Six disjoint exterior slabs; no masking, interpolation, or omitted nonzero cell.
 i,j,k=sl
 for view in (a[:i.start],a[i.stop:],a[i,:j.start],a[i,j.stop:],a[i,j,:k.start],a[i,j,k.stop:]):
  if bool((view!=0).any()):return False
 return True

def native_positions(cfg):
 h=cfg['physics']['source_h'];start=cfg['physics']['crop_global_start'];out=[]
 for shape,off in zip(shapes(cfg),OFFSETS):
  axes=[(np.arange(s,s+n,dtype=np.float64)+o)*h for s,n,o in zip(start,shape,off)]
  mesh=np.meshgrid(*axes,indexing='ij');out.append(np.stack(mesh,axis=-1).reshape(-1,3))
 return out # Embedded native coordinates, exactly global_index*h plus native staggering.

def plan(cfg):
 ns=[int(np.prod(s)) for s in shapes(cfg)];length=cfg['physics']['history_len'];slots=cfg['physics']['source_slots']
 gpu=length*sum(ns)*8/2**30;host=slots*sum(ns)*8/2**30
 return {'cropped_source_shapes':shapes(cfg),'global_start':cfg['physics']['crop_global_start'],'source_samples_by_layout':ns,'GPU_native_four_histories_GiB':gpu,'host_control_history_GiB':0.,
  'GPU_required_free_GiB':max(32.,gpu+8.+8.),'host_required_available_GiB':max(64.,host+8.+8.),'GPU_scratch_GiB':8.,'runtime_reserve_GiB':8.,'large_disk_history_GiB':0.,
  'note':'no CPU control histories allocated; conservative host>=64GiB guard retained; four actual rho/face-J histories; no unused three centre-J histories in this geometry-only diagnostic adapter; frozen operators unchanged'}

def geometry_preflight(cfg,x,v):
 from motion import factors
 p=cfg['physics'];last=x+v*float(factors(p['source_intervals']*p['dt'],p['tau'])[0]);h=p['source_h'];start=np.array(p['crop_global_start']);n=np.array(p['crop_shape']);shift=np.array(p['native_embedded_shift'])
 for pts in (x,last):
  b=np.floor((pts+shift)/h-.5).astype(int)
  if np.any(b<start) or np.any(b+1>=start+n):raise ValueError('Full CIC support not contained in fixed globally aligned crop')
 q=observation(cfg)[0]
 if not np.all((q>0)&(q<1)):raise ValueError('Original observer outside physical domain')
 return {'all400k_prescribed_support_inside_crop':True,'complete_exterior_zero_proof_required_each_interval':True,'source_coordinates':'embedded full-global index+h staggering; same coordinates as native canonical grid; no local-origin arithmetic reassociation',
  'rho_location':'(i+.5,j+.5,k+.5)*h','Jx_location':'(i,j+.5,k+.5)*h','Jy_location':'(i+.5,j,k+.5)*h','Jz_location':'(i+.5,j+.5,k)*h','observation_coordinates':'original physical query_points + canonical embedded shift(.06,.06,.06)',**plan(cfg)}
