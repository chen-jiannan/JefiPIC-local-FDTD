"""Prescribed cloud kinematics and an independent continuous point-charge LW sum."""
import math
import numpy as np

def factors(t,tau):
 t=np.asarray(t,float);u=np.clip(t/tau,0.,1.)
 v=10*u**3-15*u**4+6*u**5;d=tau*(2.5*u**4-3*u**5+u**6)
 d=np.where(t<=0,0.,np.where(t>=tau,t-.5*tau,d));a=np.where((t>0)&(t<tau),30*u*u*(1-u)*(1-u)/tau,0.)
 return d,v,a

def state(x0,vt,t,tau):
 d,v,a=factors(t,tau)
 return x0+vt*np.asarray(d)[...,None],vt*np.asarray(v)[...,None],vt*np.asarray(a)[...,None]

def cpu_lw_pairs(x0,vt,q,point,t,tau,iterations=64):
 """Every row represents BOTH the moving electron and its original stationary ion."""
 x0=np.asarray(x0,float);vt=np.asarray(vt,float);p=np.asarray(point,float);R0=p-x0;r0=np.linalg.norm(R0,axis=1)
 beta=np.linalg.norm(vt,axis=1)
 if np.any(beta>=1) or np.any(r0<1e-8):raise ValueError('Superluminal/singular prescribed reference')
 xn,_,_=state(x0,vt,float(t),tau);rn=np.linalg.norm(p-xn,axis=1);pad=64*np.finfo(float).eps*(1+abs(t)+rn)
 lo=t-rn/(1-beta)-pad;hi=t-rn/(1+beta)+pad
 for _ in range(iterations):
  mid=(lo+hi)*.5;x,_,_=state(x0,vt,mid,tau);f=mid+np.linalg.norm(p-x,axis=1)-t
  hi=np.where(f>0,mid,hi);lo=np.where(f<=0,mid,lo)
 tr=(lo+hi)*.5;x,v,a=state(x0,vt,tr,tau);R=p-x;r=np.linalg.norm(R,axis=1)
 if np.any(r<1e-8):raise ValueError('LW reference singular at an observation')
 n=R/r[:,None];k=1-np.sum(n*v,axis=1)
 ee=((1-np.sum(v*v,axis=1))[:,None]*(n-v)/r[:,None]**2+np.cross(n,np.cross(n-v,a))/r[:,None])/(k[:,None]**3)
 bb=np.cross(n,ee);ei=R0/r0[:,None]**3
 out=np.concatenate((ee-ei,bb),axis=1)*(q/(4*np.pi))
 # Neutral pairs outside the physical light cone are exactly zero, not omitted particles.
 out[t<=r0]=0.
 return out,{'max_lightcone_residual':float(np.max(abs(tr+r-t))),'min_particle_observer_distance':float(min(r.min(),r0.min()))}

def cpu_lw_sum(*args,iterations=64):
 a,quality=cpu_lw_pairs(*args,iterations=iterations)
 return a.sum(axis=0),quality
