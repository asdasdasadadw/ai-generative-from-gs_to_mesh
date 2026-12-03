"""Local support for refinement from spatially coincident depth measurements."""
import numpy as np,torch
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
class Support:
 def __init__(self,f,D):
  rng=np.random.default_rng(45);pts=[];views=[];w=[]
  for i,(K,T,d,a,m,r) in enumerate(zip(*(f[k] for k in ['K','w2c','gs_depth','gs_alpha','mask','reliability']))):
   y,x=np.where(m.astype(bool)&(a>=170)&np.isfinite(d)&(d>0))
   if r<.1 or not len(x):continue
   idx=rng.choice(len(x),min(7000,len(x)),replace=False);x=x[idx];y=y[idx]
   p=(np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K).T)*d[y,x,None]
   pts.append((p-T[:3,3])@T[:3,:3]);views.extend([i]*len(x));w.extend([r]*len(x))
  self.p=np.concatenate(pts);self.views=np.asarray(views);self.w=np.asarray(w);self.D=D
 def gate(self,v,o,h,shape):
  # Distinct supporting cameras per control node, with residual-dependent damping.
  near=cKDTree(v).query(self.p)[0]/self.D
  idx=np.rint((self.p-o)/h).astype(int)
  ok=((idx>=0)&(idx<shape)).all(1)&(near<.065)
  mass=np.zeros(shape);sq=np.zeros(shape)
  for i in np.unique(self.views):
   sel=ok&(self.views==i);g=np.zeros(shape)
   np.add.at(g,tuple(idx[sel].T),self.w[sel]/(1+(near[sel]/.025)**2))
   g=gaussian_filter(g,1.25,mode='constant')
   mass+=g;sq+=g*g
  effective=mass**2/(sq+1e-12)
  nonzero=mass[mass>1e-5];reg=.18*np.percentile(nonzero,80) if nonzero.size else 1
  strength=mass/(mass+reg)*np.clip((effective-.65)/2.6,0,1)
  return torch.as_tensor(.08+.92*strength,dtype=torch.float32,device='cuda')[...,None]
