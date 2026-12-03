"""Fit-only multiscale deformation. No access to held-out images."""
from shared import *
from local import Support
import argparse,time,itertools,trimesh,torch
import nvdiffrast.torch as dr
from scipy.ndimage import map_coordinates,distance_transform_edt
a=argparse.ArgumentParser()
a.add_argument('case');a.add_argument('variant');a.add_argument('--steps',type=int,default=85)
args=a.parse_args();c=args.case;vname=args.variant
O=work(c,vname)
O.mkdir(exist_ok=True,parents=True)
if (O/'ready').exists():quit()
start=time.time();torch.manual_seed(1234)
ctx=dr.RasterizeCudaContext()
def T(x,d=torch.float32):return torch.as_tensor(np.ascontiguousarray(x),dtype=d,device='cuda')
m=read(src(c,vname));low=m.copy() if vname=='previous' else read(gen(c)/vname/'proxy.ply')
M=np.eye(4)
if vname!='previous' and (O/'transform.json').exists():
 M=np.array(load(O/'transform.json')['matrix'])
 for obj in (m,low):obj.apply_transform(M)
f=dict(np.load(fit(c)));D=scale(c);ids0=np.arange(len(f['mask']))
mask=f['mask'][ids0].astype(bool);H,W=mask.shape[1:]
gt=T(mask);d=f['gs_depth'][ids0]
valid=T((f['gs_alpha'][ids0]>=166)&(d>0)&np.isfinite(d)&mask)
depth=T(np.where(np.isfinite(d),d,0));K,C=T(f['K'][ids0]),T(f['w2c'][ids0])
weights=T(f['reliability'][ids0]);weights=weights/weights.sum()
r=np.sqrt(mask.sum((1,2))/np.pi).clip(10)
dist=T(np.stack([np.minimum(2.5,(distance_transform_edt(x)+distance_transform_edt(~x))/s) for x,s in zip(mask,r)]))
# Positive camera depth, with adaptive clipping for objects far from the camera.
nz=d[mask&(d>0)&np.isfinite(d)]
near=max(.005*D,.12*np.percentile(nz,.2));far=np.percentile(nz,99.8)+3*D
def render(v,faces):
 cam=v@C[:,:3,:3].transpose(1,2)+C[:,None,:3,3]
 p=cam@K.transpose(1,2);z=cam[...,2]
 clip=torch.stack([2*(p[...,0]+.5*z)/W-z,2*(p[...,1]+.5*z)/H-z,((far+near)*z-2*far*near)/(far-near),z],-1).contiguous()
 rast,_=dr.rasterize(ctx,clip,faces,resolution=(H,W),grad_db=False)
 hit=(rast[...,3:]>0).float()
 alpha=dr.antialias(hit,rast,clip,faces)[...,0].clamp(0,1)
 pred=dr.interpolate(z[...,None].contiguous(),rast,faces)[0][...,0]
 overlap=hit[...,0]*valid
 err=((pred-depth)/D).square()
 rho=.105*torch.atan((err+.000009).sqrt()/.105)
 dep=(rho*overlap).sum((1,2))/overlap.sum((1,2)).clamp_min(1)
 inter=(alpha*gt).sum((1,2));iou=inter/(alpha+gt-alpha*gt).sum((1,2)).clamp_min(1)
 edge=((alpha-gt).square()*(1+4*dist)).sum((1,2))/gt.sum((1,2)).clamp_min(1)
 mismatch=1-iou+.55*edge+2.5*dep
 # Bound influence of mismatched views without suppressing all difficult views.
 loss=(weights*1.6*torch.log1p(mismatch/1.6)).sum()
 return loss,(weights*iou).sum(),(weights*dep).sum()
def basis(v,o,h,shape):
 x=(v-o)/h;k=np.floor(x).astype(int);t=x-k
 b=np.stack([(1-t)**3,3*t**3-6*t**2+4,-3*t**3+3*t**2+3*t+1,t**3],2)/6
 d=np.array(list(itertools.product(range(4),repeat=3)))
 ids=sum((k[:,j,None]-1+d[:,j])*int(np.prod(shape[j+1:])) for j in range(3))
 w=np.prod([b[:,j,d[:,j]] for j in range(3)],axis=0)
 return T(ids,torch.long),T(w)
def apply(v,o,h,g):
 q=((v-o)/h).T
 return v+np.column_stack([map_coordinates(g[...,j],q,order=3,prefilter=False,mode='nearest') for j in range(3)])
def regular(g,h):
 # Penalize deviation of the deformation gradient from a local rotation.
 r=g[:-1,:-1,:-1]
 J=torch.stack([g[1:,:-1,:-1]-r,g[:-1,1:,:-1]-r,g[:-1,:-1,1:]-r],-1)/h
 I=torch.eye(3,device='cuda');F=I+J
 strain=((F.transpose(-1,-2)@F-I)**2).sum((-1,-2))
 bend=sum(J.diff(dim=j).square().sum((-1,-2)).mean() for j in range(3))
 peak=torch.linalg.matrix_norm(J,ord='fro').amax()
 return args.reg*(.20*strain.mean()+.24*bend+.032*strain.square().mean()+.006*peak.square())+.25*torch.relu(peak-.84).square(),peak
from surface import Coverage
coverage=Coverage(f,ids0,D);support=Support(f,D)
levels=([4,7,11,17,25,36,50] if vname!='previous' else [])+[22,39,62]
args.reg=.27
hist=[]
save(O/'start.json',dict(matrix=M.tolist(),frames=f['names'][ids0].tolist(),weights=weights.cpu().tolist(),levels=levels,reg=args.reg,steps=args.steps))
for li,n in enumerate(levels):
 local=n in [22,39,62];proxy=m if local or n>=36 else low
 v=np.array(proxy.vertices);faces=T(proxy.faces,torch.int32)
 h=D/n;o=np.min(m.vertices,0)-3*h
 shape=tuple(np.ceil((np.max(m.vertices,0)-o)/h).astype(int)+4)
 if np.prod(shape)>4000000:raise ValueError('Grid too large')
 ids,w=basis(v,o,h,shape);x=T(v)
 g=torch.nn.Parameter(torch.zeros((*shape,3),device='cuda'))
 gate=support.gate(v,o,h,shape) if local else 1.
 args.reg=.85 if local else .27
 opt=torch.optim.Adam([g],lr=h*.05);best=None
 for step in range(args.steps+1):
  opt.zero_grad(set_to_none=True)
  opt.param_groups[0]['lr']=h*(.024 if local else .056)*(.035+.965*(.5+.5*np.cos(np.pi*step/args.steps)))
  field=g*gate
  disp=(field.reshape(-1,3)[ids]*w[...,None]).sum(1)
  data,iou,dep=render(x+disp,faces)
  reg,peak=regular(field,h)
  loss=data+reg+.38*(disp/D).square().sum(1).mean()
  if coverage is not None:loss=loss+(1.4 if local else 2.8)*coverage.loss(x+disp,step)
  score=float(loss.detach())
  if not np.isfinite(score):raise ValueError('nonfinite objective')
  if float(peak.detach())<.93 and (best is None or score<best[0]):
   best=(score,field.detach().clone(),step,float(iou.detach()),float(dep.detach()),float(peak.detach()))
  loss.backward();opt.step()
 g0=best[1].cpu().numpy().astype(float)
 np.savez_compressed(O/f'warp{n}.npz',o=o,h=h,g=g0)
 for mesh in (m,low):mesh.vertices=apply(np.array(mesh.vertices),o,h,g0)
 if n in [25,50,22,39,62]:m.export(O/f'level{n}.ply')
 hist.append(dict(level=n,objective=best[0],step=best[2],fit_iou=best[3],depth_loss=best[4],peak=best[5],seconds=time.time()-start))
 save(O/'fit.json',hist);print(c,vname,n,round(best[3],4),round(best[4],4),round(time.time()-start,1),flush=True)
(O/'ready').touch()
