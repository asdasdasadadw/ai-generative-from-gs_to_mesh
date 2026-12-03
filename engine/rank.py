"""Fit-only decisions. Never load held-out masks, reference meshes or subject labels."""
from shared import *
from evaluate import rays_for,make_scene,silhouette_scores,o3d
import subprocess,shutil
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

def observe(m,f,D):
 s=make_scene(m);rows=[]
 for i,mask in enumerate(f['mask'].astype(bool)):
  rays=rays_for(f['K'][i],f['w2c'][i],*mask.shape)
  z=s.cast_rays(o3d.core.Tensor(rays),nthreads=2)['t_hit'].numpy().reshape(mask.shape)
  d=f['gs_depth'][i];valid=(f['gs_alpha'][i]>=128)&(d>0)&np.isfinite(d)&mask
  pred=np.isfinite(z);score=silhouette_scores(pred,mask)
  err=np.minimum(.1,abs(z[valid]-d[valid])/D)
  rows.append(dict(frame=str(f['names'][i]),iou=score['iou'],f1=score['boundary_f1_2px'],depth=float(err.mean()) if len(err) else .1,coverage=float((pred&valid).sum()/max(1,valid.sum()))))
 return rows

def means(rows,w=None):
 return {k:float(np.average([r[k] for r in rows],weights=w)) for k in ['iou','f1','depth','coverage']}

def clean(m):
 # Remove only disconnected dust, bounded by total area. No arbitrary largest-component crop.
 i,j=m.edges.T;n=len(m.vertices)
 _,labels=connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(n,n)),directed=False)
 ids=labels[m.faces[:,0]];areas=np.bincount(ids,weights=m.area_faces)/max(1e-12,m.area)
 small=areas<.00025;frac=float(areas[small].sum())
 if 0<frac<.004:
  m.update_faces(~small[ids]);m.remove_unreferenced_vertices()
 else:frac=0.
 return frac,int((areas>=.001).sum())

def distortion(m,b):
 if not np.array_equal(m.faces,b.faces):raise ValueError('Changed connectivity before cleanup')
 a=m.faces[::max(1,len(m.faces)//60000)]
 def lengths(v):return np.linalg.norm(v[a]-v[np.roll(a,1,axis=1)],axis=2).ravel()
 r=np.log(np.maximum(lengths(m.vertices),1e-10)/np.maximum(lengths(b.vertices),1e-10))
 return float(np.percentile(abs(r-np.median(r)),95))

def source_base(c,v):
 if v!='previous':return src(c,v)
 return P/'inputs'/c/'original.ply'

def candidates(c,v):
 if v=='previous':yield 'base',prev(c)
 for p in sorted(work(c,v).glob('level*.ply')):yield p.stem,p

def inspect(c,v):
 f=dict(np.load(fit(c)));w=f['reliability'];D=scale(c)
 base=read(source_base(c,v));scores={}
 for key,path in candidates(c,v):
  dest=work(c,v)/'scores'/(key+'.json')
  if dest.exists() and dest.stat().st_mtime>path.stat().st_mtime:
   scores[key]=load(dest);continue
  m=read(path);strain=distortion(m,base)
  removed,n=clean(m) if key!='base' else (0.,clean(m.copy())[1])
  rows=observe(m,f,D);a=means(rows,w)
  # Combine average and lower-tail agreement. Discourage strong local stretch,
  # large secondary fragments and open meshes without treating closure as truth.
  per=np.array([r['iou']+.32*r['f1']-1.7*r['depth'] for r in rows])
  keep=w>.25;tail=float(np.percentile(per[keep],20)) if keep.any() else float(np.min(per))
  score=.85*np.average(per,weights=w)+.15*tail-.043*strain-.04*max(0,strain-.5)-.003*min(4,max(0,n-1))+.004*int(m.is_watertight)
  scores[key]=dict(score=float(score),metrics=a,strain=strain,removed_area=removed,components=n,watertight=bool(m.is_watertight),views=rows,mesh_sha=sha(path))
  save(dest,scores[key])
 return scores

def intersections(path):
 p=subprocess.run([os.getenv('MESH_CHECK_PY',sys.executable),str(E/'intersections.py'),str(path)],capture_output=True,text=True,check=True)
 return int(p.stdout.splitlines()[-1])

def materialize(c,v,key,record):
 p=dict(candidates(c,v))[key]
 if sha(p)!=record['mesh_sha']:raise ValueError('Stale candidate')
 if not record['removed_area']:return p
 dest=work(c,v)/'scores'/(key+'.ply')
 if not dest.exists():
  m=read(p);clean(m);m.export(dest)
 return dest

def choose(c,variants,final=True):
 plan=load(gen(c)/'plan.json')
 allscores={};paths={};rejected={};best={}
 prevbad=intersections(prev(c))
 for v in variants:
  assert (work(c,v)/'ready').exists(),(c,v)
  scores=inspect(c,v)
  for k in sorted(scores,key=lambda k:-scores[k]['score']):
   tag=v+'/'+k;r=scores[k];p=materialize(c,v,k,r);bad=intersections(p)
   if bad>prevbad:rejected[tag]=bad;continue
   r['intersections']=bad;paths[tag]=p;allscores[tag]=r;best[v]=tag;break
  if v not in best:continue
 base=inspect(c,'previous')['base']
 paths['previous/base']=prev(c);allscores['previous/base']=base
 # Switching to a different generated shape costs more evidence than a small polish.
 def utility(tag):
  return allscores[tag]['score']-(0 if tag=='previous/base' else .001 if tag.startswith('previous/') else .008)
 def win(tags):return max(tags,key=utility)
 incumbent=win(['previous/base',best['previous']])
 q=allscores[incumbent];a=q['metrics']
 retry=bool(plan['retry_single'])
 need=bool(a['iou']<.9 or a['f1']<.78 or q['strain']>.35 or plan['axes']['rotate_major_axis'] or 'cross_view_mask_conflict' in plan['reasons'])
 allowed=[incumbent]
 if need and 'auto' in best:allowed.append(best['auto'])
 if need and retry and 'single' in best:allowed.append(best['single'])
 budget=win(allowed)
 # The quality-first policy actually runs both input variants as a controlled ablation.
 winner=win(list(allscores))
 record=dict(case=c,selected=winner,budget_choice=budget,needs_generation=need,retry_single=retry,polish=incumbent,best=best,rejected=rejected,fit=allscores,source=str(paths[winner].relative_to(P)),sha256=sha(paths[winner]),old_intersections=prevbad)
 if final:
  out=P/'selected'/c;out.mkdir(parents=True,exist_ok=True)
  if (out/'ready').exists():
   if load(out/'decision.json')['sha256']!=record['sha256']:raise ValueError('Refusing to change frozen result')
  else:
   shutil.copyfile(paths[winner],out/'mesh.ply');save(out/'decision.json',record);(out/'ready').touch()
 return record,paths

if __name__=='__main__':
 c=sys.argv[1];mode=sys.argv[2]
 if mode=='choose':
  r,_=choose(c,['previous','auto','single']);print(c,r['selected'],r['budget_choice'])
 else:print(c,mode,{k:round(v['score'],4) for k,v in inspect(c,mode).items()})
