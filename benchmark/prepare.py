"""LINEMOD real RGB-D transfer. No candidate mesh or test score enters selection."""
import argparse,json,io,zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image
import trimesh
from fetch import REV
P=Path(__file__).resolve().parent
CASES={6:'lm_cat',9:'lm_duck',14:'lm_lamp'}
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def select(g,info):
 ids=sorted(g,key=int)
 R=np.array([g[i][0]['cam_R_m2c'] for i in ids]).reshape(-1,3,3)
 t=np.array([g[i][0]['cam_t_m2c'] for i in ids])
 eye=unit(-np.einsum('nji,nj->ni',R,t))
 # Fixed 8 low + 4 high fit directions, 6 interleaved evaluation directions.
 a=np.deg2rad(np.r_[np.arange(8)*45,np.arange(4)*90+22.5,np.arange(6)*60+15])
 e=np.deg2rad([24]*8+[57]*4+[19,43,61,19,43,61])
 target=np.c_[np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)]
 angle=np.degrees(np.arccos(np.clip(target@eye.T,-1,1)))
 visible=np.array([info[i][0]['visib_fract'] for i in ids])
 cost=angle+30*(1-visible)[None,:]+.018*(t[:,2]-t[:,2].min())[None,:]
 _,sel=linear_sum_assignment(cost)
 return [ids[i] for i in sel]
def prepare(i,remote):
 c=CASES[i];dest=P/'data'/c;dest.mkdir(parents=True,exist_ok=True);rgba=dest/'fit_rgba';rgba.mkdir(exist_ok=True)
 z=zipfile.ZipFile(P/'source/scene.zip');src=f'test/{i:06d}/'
 read=lambda n:json.loads(z.read(src+n+'.json'))
 g,cam,info=map(read,['scene_gt','scene_camera','scene_gt_info'])
 ids=select(g,info)
 data=[];pts=[]
 for j,s in enumerate(ids):
  key=f'{int(s):06d}';img=lambda kind,suffix='':np.array(Image.open(io.BytesIO(z.read(src+kind+'/'+key+suffix+'.png'))))
  rgb=img('rgb')[...,:3];d=img('depth').astype('f')*cam[s]['depth_scale'];mask=img('mask_visib','_000000')>0
  y,x=np.where(mask);h=w=320;x0=int(np.clip((x.min()+x.max()+1-w)//2,0,640-w));y0=int(np.clip((y.min()+y.max()+1-h)//2,0,480-h))
  sl=np.s_[y0:y0+h,x0:x0+w];assert mask[sl].sum()==mask.sum()
  rgb=rgb[sl];d=d[sl];mask=mask[sl]
  K=np.array(cam[s]['cam_K']).reshape(3,3);K[:2,2]-=[x0,y0]
  gt=g[s][0];assert gt['obj_id']==i
  T=np.eye(4);T[:3,:3]=np.array(gt['cam_R_m2c']).reshape(3,3);T[:3,3]=gt['cam_t_m2c']
  ok=mask&(d>0);d=np.where(ok,d,0)
  data.append(dict(names='frame_'+key,K=K,w2c=T,mask=mask,gs_alpha=ok.astype('uint8')*255,gs_depth=d,gs_rgb=rgb,rgb=rgb))
  if j<12:
   y,x=np.where(ok);q=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K).T*d[y,x,None]
   pts.append((q-T[:3,3])@T[:3,:3])
   Image.fromarray(np.dstack([rgb,mask.astype('uint8')*255])).save(rgba/f'{j:02d}.png')
 lo,hi=np.percentile(np.concatenate(pts),[.5,99.5],axis=0);center=(lo+hi)/2;scale=float((hi-lo).max())
 for row in data:
  T=row['w2c'];T[:3,3]=(T[:3,:3]@center+T[:3,3])/scale;row['gs_depth']/=scale
 for k,rows in [('fit',data[:12]),('eval',data[12:])]:
  np.savez_compressed(dest/(k+'.npz'),**{name:np.stack([r[name] for r in rows]) for name in rows[0]})
 np.savez_compressed(dest/'photos.npz',names=[v['names'] for v in data[:12]],**{f'gt_{j}':v['rgb'] for j,v in enumerate(data[:12])})
 # Reference is written only after all observations are finalized. No alignment by ICP.
 model=zipfile.ZipFile(P/'source/lm_models.zip').read(f'models/obj_{i:06d}.ply')
 m=trimesh.load(io.BytesIO(model),file_type='ply',process=False);m.vertices=(m.vertices-center)/scale;m.export(dest/'reference.ply')
 manifest=dict(case=c,source='BOP LINEMOD lm_test_bop19 real RGB-D',revision=REV,object_id=i,license='CC BY 4.0 per dataset card',caveat='BOP poses and visibility masks use model annotations. GS keys contain sensor RGB/depth for interface compatibility.',fit=[r['names'] for r in data[:12]],eval=[r['names'] for r in data[12:]],unit_mm=scale,center_mm=center.tolist(),render_archives=[None,str(remote/'data'/c/'photos.npz')],scale=1.)
 (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
 print(c,round(scale,2),[round(v['w2c'][2,3],2) for v in data[:12]],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--remote',type=Path,default=P);a=p.parse_args()
 for i in CASES:prepare(i,a.remote)
