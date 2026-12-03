import json,numpy as np
from evaluate_3d import P,mesh,scene,o3d
report={}
for name in ['lm_iron','lm_holepuncher','lm_benchvise']:
 d=P/'data'/name
 f=dict(np.load(d/'fit.npz'));assert len(f['names'])==12
 manifest=json.loads((d/'manifest.json').read_text());assert len(manifest['eval'])==6 and not set(manifest['fit'])&set(manifest['eval'])
 g=scene(mesh(d/'reference.ply'))
 rows=[]
 for k,t,m,z in zip(f['K'],f['w2c'],f['mask'],f['gs_depth']):
  y,x=np.indices(m.shape);v=np.stack([x,y,np.ones(m.shape)],2)@np.linalg.inv(k).T@t[:3,:3]
  eye=-t[:3,:3].T@t[:3,3]
  rays=np.concatenate([np.broadcast_to(eye,v.shape),v],axis=-1).astype('f')
  hit=g.cast_rays(o3d.core.Tensor(rays),nthreads=2)['t_hit'].numpy()
  pred=np.isfinite(hit);ok=m&pred&(z>0)
  rows.append(dict(camera_mask_overlap=float((m&pred).sum()/(m|pred).sum()),median_sensor_delta_mm=float(np.median(abs(z[ok]-hit[ok]))*manifest['unit_mm'])))
 report[name]=rows;print(name,[(k,round(np.mean([r[k] for r in rows]),4)) for k in rows[0]])
(P/'extension_checks.json').write_text(json.dumps(report,indent=2))
