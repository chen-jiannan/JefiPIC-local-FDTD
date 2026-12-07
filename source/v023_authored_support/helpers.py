from __future__ import annotations
import importlib.util, json, math, os, sys, types
from pathlib import Path
import numpy as np

def load_module(path,name):
    path=Path(path).expanduser().resolve()
    if str(path.parent) not in sys.path: sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,str(path))
    if spec is None or spec.loader is None: raise ImportError(path)
    m=importlib.util.module_from_spec(spec); sys.modules[name]=m; spec.loader.exec_module(m); return m

def ensure_jefipic(root):
    root=Path(root).expanduser().resolve()
    for c in (root,root/"JefiPIC-charge_cobservation"):
        if (c/"EMsolver"/"solver.py").is_file() and (c/"Particle_transport"/"main.py").is_file():
            if str(c) not in sys.path: sys.path.insert(0,str(c))
            return c
    raise FileNotFoundError(root)

def load_parent_case(path):
    with np.load(path,allow_pickle=False) as z:
        req=["config_json","particle_initial_position","particle_initial_velocity","particle_macro_charge"]
        miss=[k for k in req if k not in z.files]
        if miss: raise KeyError(f"{path}: missing {miss}")
        cfg=json.loads(str(np.asarray(z["config_json"]).item()))
        p=np.asarray(z["particle_initial_position"],dtype=np.float64)
        v=np.asarray(z["particle_initial_velocity"],dtype=np.float64)
        q=np.asarray(z["particle_macro_charge"],dtype=np.float64)
    return cfg,p,v,q

def load_surface_case(host_pkg,sample_dir,pml=10,guard=8):
    if str(host_pkg) not in sys.path: sys.path.insert(0,str(host_pkg))
    from jefipic_local_fdtd.case import load_surface_case,build_local_geometry,validate_geometry
    c=load_surface_case(sample_dir); g=build_local_geometry(c,pml,guard); gd=validate_geometry(c,g)
    return c,g,gd

def distance_points_to_box(points,bounds):
    p=np.asarray(points,float)
    b=np.asarray(bounds,float)
    lo=np.array([b[0],b[2],b[4]]); hi=np.array([b[1],b[3],b[5]])
    d=np.maximum(np.maximum(lo-p,0.0),p-hi)
    return np.linalg.norm(d,axis=1)

def compact_cloud(parent_pos,parent_vel,parent_q,npart,target_center,compress=0.06):
    n=min(int(npart),len(parent_pos))
    p=np.asarray(parent_pos[:n],float)
    v=np.asarray(parent_vel[:n],float)
    q=np.asarray(parent_q[:n],float)
    if np.max(np.abs(q-q[0]))>1e-12*max(abs(float(q[0])),1e-30):
        raise ValueError("Gate7B requires uniform parent macro charge")
    center=np.mean(p,axis=0)
    rel=(p-center)*float(compress)
    # bound the reduced cloud radius to avoid touching PEC
    r=np.max(np.linalg.norm(rel,axis=1))
    if r>0.006:
        rel*=0.006/r
    pnew=np.asarray(target_center,float)[None,:]+rel
    # preserve total charge of the full parent bank while preserving q/m:
    weight=len(parent_pos)/float(n)
    qnew=float(q[0])*weight
    mass_scale=weight
    return pnew,v.copy(),qnew,mass_scale,{"selected_parent_particles":n,"macro_weight_scale":weight,"compressed_radius_max":float(np.max(np.linalg.norm(rel,axis=1)))}

def make_crop(points,spacing=0.01,margin=3):
    pts=np.asarray(points,float); h=float(spacing)
    lo=np.floor(np.min(pts,axis=0)/h).astype(int)-int(margin)
    hi=np.floor(np.max(pts,axis=0)/h).astype(int)+int(margin)
    lo=np.maximum(lo,0); hi=np.minimum(hi,np.floor(1.0/h).astype(int)-1)
    shape=hi-lo+1
    left=lo*h
    return {"shape":tuple(map(int,shape)),"spacing":(h,h,h),"left_boundary":tuple(map(float,left))}

def surface_observation_specs(case):
    specs=[]
    for face in range(6):
        sl=case.face_slice(face)
        nu,nv=map(int,case.face_shapes[face])
        pts=case.xyz[sl].reshape(nu,nv,3)
        if face in (0,1):
            h1=float(np.linalg.norm(pts[min(1,nu-1),0]-pts[0,0])) if nu>1 else case.metadata["source5_spec"]["spacing"][1]
            h2=float(np.linalg.norm(pts[0,min(1,nv-1)]-pts[0,0])) if nv>1 else case.metadata["source5_spec"]["spacing"][2]
            spacing=(case.metadata["source5_spec"]["spacing"][0],h1,h2)
            shape=(1,nu,nv)
        elif face in (2,3):
            h1=float(np.linalg.norm(pts[min(1,nu-1),0]-pts[0,0])) if nu>1 else case.metadata["source5_spec"]["spacing"][0]
            h2=float(np.linalg.norm(pts[0,min(1,nv-1)]-pts[0,0])) if nv>1 else case.metadata["source5_spec"]["spacing"][2]
            spacing=(h1,case.metadata["source5_spec"]["spacing"][1],h2)
            shape=(nu,1,nv)
        else:
            h1=float(np.linalg.norm(pts[min(1,nu-1),0]-pts[0,0])) if nu>1 else case.metadata["source5_spec"]["spacing"][0]
            h2=float(np.linalg.norm(pts[0,min(1,nv-1)]-pts[0,0])) if nv>1 else case.metadata["source5_spec"]["spacing"][1]
            spacing=(h1,h2,case.metadata["source5_spec"]["spacing"][2])
            shape=(nu,nv,1)
        first=pts[0,0]
        left=tuple(float(first[i]-0.5*spacing[i]) for i in range(3))
        specs.append({"name":f"surface_face_{face}","shape":shape,"spacing":spacing,"left_boundary":left})
    return specs

def push_grid_spec(crop):
    return {"name":"particle_push_grid","shape":crop["shape"],"spacing":crop["spacing"],"left_boundary":crop["left_boundary"]}

def concat_surface_blocks(blocks):
    vals=[]
    for face,b in enumerate(blocks):
        a=np.asarray(b,float)
        vals.append(a.reshape(-1,6))
    return np.concatenate(vals,axis=0)

def gamma_u(v):
    vv=np.sum(np.asarray(v,float)**2,axis=1)
    gam=1.0/np.sqrt(np.maximum(1.0-vv,1e-14))
    return np.asarray(v,float)*gam[:,None]
