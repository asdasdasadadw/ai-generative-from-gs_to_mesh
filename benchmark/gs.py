"""Train actual 2DGS from the twelve calibrated fit RGB-D frames. Test files copied after training."""
import argparse,json,time,sys,os,shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
from PIL import Image
P=Path(__file__).resolve().parent
sys.path.insert(0,os.environ['GS_ROOT'])
from arguments import OptimizationParams
from scene import GaussianModel
from scene.cameras import MiniCam
from gaussian_renderer import render
from utils.graphics_utils import getProjectionMatrix
def tensor(x):return torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32)
def cam(K,T,h,w):
 fx,fy=2*np.arctan(w/(2*K[0,0])),2*np.arctan(h/(2*K[1,1]))
 proj=getProjectionMatrix(.01,100,fx,fy)
 proj[0,2]=float(2*(K[0,2]+.5)/w-1);proj[1,2]=float(2*(K[1,2]+.5)/h-1)
 view=tensor(T.T);return MiniCam(w,h,fy,fx,.01,100,view,view@proj.T.cuda())
def train(case,steps=1800):
 t=time.monotonic();torch.manual_seed(25);np.random.seed(25);rng=np.random.default_rng(25)
 src=P/'data'/case;out=P/'data'/(case+'_gs');out.mkdir(exist_ok=True);(out/'fit_rgba').mkdir(exist_ok=True)
 f=dict(np.load(src/'fit.npz'));_,h,w=f['mask'].shape
 points=[];colors=[];cams=[]
 for K,T,img,mask,d in zip(*(f[k] for k in ['K','w2c','rgb','mask','gs_depth'])):
  cams.append(cam(K,T,h,w))
  y,x=np.where(mask&(d>0));q=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K).T*d[y,x,None]
  points.append((q-T[:3,3])@T[:3,:3]);colors.append(img[y,x]/255.)
 points=np.concatenate(points);colors=np.concatenate(colors);ok=np.flatnonzero(np.linalg.norm(points,axis=1)<.8)
 idx=rng.choice(ok,min(len(ok),30000),replace=False)
 g=GaussianModel(1);g.create_from_pcd(SimpleNamespace(points=points[idx],colors=colors[idx]),1.)
 parser=argparse.ArgumentParser();opt=OptimizationParams(parser).extract(parser.parse_args([]));opt.position_lr_max_steps=steps
 g.training_setup(opt);pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,depth_ratio=1.)
 bg=tensor(np.zeros(3));mask=tensor(f['mask'][:,None]);rgb=tensor(f['rgb'].transpose(0,3,1,2)/255.)*mask
 depth=tensor(f['gs_depth'][:,None]);valid=(depth>0).float()*mask
 order=[]
 for j in range(steps):
  if not order:order=list(rng.permutation(len(cams)))
  i=order.pop()
  if j==steps//2:g.oneupSHdegree()
  g.update_learning_rate(j);r=render(cams[i],g,pipe,bg)
  a=r['rend_alpha'];z=r['surf_depth'];color=r['render']
  target=mask[i];area=target.sum()
  rgb_loss=(color-rgb[i]).abs().mean(0).sum()/area
  alpha_loss=(a-target).abs().sum()/area
  dz=(z-depth[i]).abs()
  depth_loss=(.05*torch.atan(dz/.05)*valid[i]*a.detach()).sum()/area
  loss=rgb_loss+.28*alpha_loss+.65*depth_loss
  if not torch.isfinite(loss):raise ValueError('nonfinite loss')
  g.optimizer.zero_grad(set_to_none=True);loss.backward();g.optimizer.step()
  if j%300==0:print(case,j,float(loss),time.monotonic()-t,flush=True)
 g.save_ply(str(out/'gaussians.ply'))
 rows=[];coverage=[]
 with torch.no_grad():
  for i,v in enumerate(cams):
   r=render(v,g,pipe,bg);a=r['rend_alpha'][0].clamp(0,1).cpu().numpy()*f['mask'][i]
   z=r['surf_depth'][0].cpu().numpy();z=np.where((a>=.5)&np.isfinite(z)&(z>0),z,0).astype('f')
   rgb=r['render'].permute(1,2,0).cpu().numpy()
   rgb=np.uint8(np.round(255*np.clip(rgb/np.maximum(.05,a[...,None]),0,1)))
   alpha=np.uint8(np.round(a*255));rows.append((rgb,alpha,z))
   coverage.append(float((z>0).sum()/f['mask'][i].sum()))
   Image.fromarray(np.dstack([rgb,alpha])).save(out/'fit_rgba'/f'{i:02d}.png')
 f['gs_rgb'],f['gs_alpha'],f['gs_depth']=map(np.stack,zip(*rows))
 np.savez_compressed(out/'fit.npz',**f)
 for n in ['eval.npz','photos.npz','reference.ply']:shutil.copyfile(src/n,out/n)
 m=json.loads((src/'manifest.json').read_text());m.update(case=out.name,render_archives=[None,str(out/'photos.npz')],source='BOP LM 12 fit RGB-D views, depth-initialized and supervised 2DGS',caveat='Fitting GS depth is rendered median. Evaluation depth remains sensor depth. Masks use BOP annotations. This is paired with the same RGB-D object, not an independent fourth object.',steps=steps,points=len(idx),seconds=time.monotonic()-t,fit_valid_depth_coverage=coverage,peak_gib=torch.cuda.max_memory_allocated()/2**30)
 (out/'manifest.json').write_text(json.dumps(m,indent=2))
 print('DONE',case,m['seconds'],m['peak_gib'],np.mean(coverage),flush=True)
if __name__=='__main__':
 for c in sys.argv[1:]:train(c)
