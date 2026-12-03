"""Reference mesh evaluation, without re-alignment or scale fitting. Run only after decisions freeze."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,open3d as o3d,trimesh
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mesh(p):
 m=trimesh.load(p,force='mesh',process=False)
 if not np.isfinite(m.vertices).all() or m.area<=0:raise ValueError(p)
 return m
def scene(m):
 s=o3d.t.geometry.RaycastingScene(nthreads=3)
 s.add_triangles(o3d.core.Tensor(np.asarray(m.vertices,dtype='f')),o3d.core.Tensor(np.asarray(m.faces,dtype='uint32')))
 return s
def one_way(m,n,s,rng,count,extent):
 # Independent uniform area samples. Distances are to closest triangles, not to sampled points.
 ids=rng.choice(len(m.faces),count,p=m.area_faces/m.area)
 a,b=rng.random((2,count));a=np.sqrt(a)
 bary=np.c_[1-a,a*(1-b),a*b]
 xyz=np.einsum('ij,ijk->ik',bary,m.triangles[ids])
 q=s.compute_closest_points(o3d.core.Tensor(xyz.astype('f')),nthreads=3)
 d=np.linalg.norm(q['points'].numpy()-xyz,axis=1)
 cos=np.einsum('ij,ij->i',m.face_normals[ids],n.face_normals[q['primitive_ids'].numpy()]).clip(-1,1)
 return dict(mean=float(d.mean()),p95=float(np.percentile(d,95)),abs_cos=float(abs(cos).mean()),signed_cos=float(cos.mean()),hit_1=float((d<=extent*.01).mean()),hit_2=float((d<=extent*.02).mean()))
def f1(a,b):return 2*a*b/max(1e-12,a+b)
def run(c,paths,count):
 data=P/'data'/c;meta=json.loads((data/'manifest.json').read_text());ref=data/'reference.ply';g=mesh(ref);s=scene(g)
 L=float(g.extents.max());mm=meta['unit_mm']
 report=dict(case=c,reference_sha256=sha(ref),reference_extent_mm=L*mm,reference_extent_units=L,points_per_direction_per_seed=count,seeds=[1907,3119,4523],methods={})
 for k,p in paths.items():
  m=mesh(p);t=scene(m);rows=[]
  for seed in report['seeds']:
   a=one_way(m,g,s,np.random.default_rng(seed+1),count,L)
   b=one_way(g,m,t,np.random.default_rng(seed),count,L)
   avg=lambda key:(a[key]+b[key])/2
   vals=dict(chamfer_mm=avg('mean')*mm,chamfer_pct=avg('mean')/L*100,normal_consistency=avg('abs_cos'),signed_normal=avg('signed_cos'),precision_1=a['hit_1'],recall_1=b['hit_1'],f1_1=f1(a['hit_1'],b['hit_1']),f1_2=f1(a['hit_2'],b['hit_2']),pred_to_ref_p95_mm=a['p95']*mm,ref_to_pred_p95_mm=b['p95']*mm)
   rows.append(dict(summary=vals,pred_to_reference=a,reference_to_pred=b))
  agg=lambda func:{key:float(func([row['summary'][key] for row in rows])) for key in rows[0]['summary']}
  report['methods'][k]=dict(sha256=sha(p),mean=agg(np.mean),mc_std=agg(np.std),seeds=rows)
  print(c,k,{key:round(v,5) for key,v in agg(np.mean).items()},flush=True)
 return report
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('case');a.add_argument('--previous',type=Path);a.add_argument('--selected',type=Path);a.add_argument('--out',type=Path);a.add_argument('--count',type=int,default=50000);args=a.parse_args()
 prev=args.previous or P.parent/'previous'/args.case/'mesh.ply'
 new=args.selected or P.parent/'selected'/args.case/'mesh.ply'
 out=args.out or P/'scores'/f'{args.case}.json';out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(run(args.case,dict(previous=prev,selected=new),args.count),indent=2))
