from __future__ import annotations
import numpy as np

class SurfaceSourceMapper:
    """One-sample version of the already-certified box surface mapper."""
    def __init__(self,area_weight,face_shapes,face_offsets,source_spec,normals=None):
        self.aw=np.asarray(area_weight,dtype=np.float64)
        self.shapes=np.asarray(face_shapes,dtype=np.int64)
        self.offsets=np.asarray(face_offsets,dtype=np.int64)
        self.spec=source_spec
        self.nx,self.ny,self.nz=map(int,source_spec["shape"])
        dx,dy,dz=map(float,source_spec["spacing"])
        self.volume=dx*dy*dz
        self.normals=None if normals is None else np.asarray(normals,dtype=np.float64)

    def tangent_project(self,y):
        a=np.asarray(y,dtype=np.float64).copy()
        if self.normals is not None:
            K=a[:,1:4]
            a[:,1:4]=K-np.sum(K*self.normals,axis=-1,keepdims=True)*self.normals
        return a

    def map_one(self,sigmaK):
        y=self.tangent_project(sigmaK)
        rho=np.zeros((self.nx,self.ny,self.nz),dtype=np.float64)
        J=np.zeros((self.nx,self.ny,self.nz,3),dtype=np.float64)
        for face in range(6):
            lo,hi=int(self.offsets[face]),int(self.offsets[face+1])
            nu,nv=map(int,self.shapes[face])
            scale=(self.aw[lo:hi]/self.volume).reshape(nu,nv)
            sig=y[lo:hi,0].reshape(nu,nv)
            K=y[lo:hi,1:4].reshape(nu,nv,3)
            if face==0:
                rho[0,:,:]+=sig*scale; J[0,:,:,:]+=K*scale[:,:,None]
            elif face==1:
                rho[-1,:,:]+=sig*scale; J[-1,:,:,:]+=K*scale[:,:,None]
            elif face==2:
                rho[:,0,:]+=sig*scale; J[:,0,:,:]+=K*scale[:,:,None]
            elif face==3:
                rho[:,-1,:]+=sig*scale; J[:,-1,:,:]+=K*scale[:,:,None]
            elif face==4:
                rho[:,:,0]+=sig*scale; J[:,:,0,:]+=K*scale[:,:,None]
            else:
                rho[:,:,-1]+=sig*scale; J[:,:,-1,:]+=K*scale[:,:,None]
        return rho,J
