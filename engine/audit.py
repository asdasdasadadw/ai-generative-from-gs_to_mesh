"""Post-decision evaluation. No values are sent to the fitting or selection code."""
from rank import *
from PIL import Image,ImageDraw
from evaluate import edge
import cv2
def evaluate_case(c):
 dest=P/'selected'/c
 assert (dest/'ready').exists()
 d=load(dest/'decision.json')
 assert sha(dest/'mesh.ply')==d['sha256']
 f=dict(np.load(P/'inputs'/c/'eval.npz'));assert not set(f['names'])&set(np.load(raw(c))['names'])
 tags=dict(previous='previous/base',polish=d['polish'],budget=d['budget_choice'],selected=d['selected'])
 for v in ['auto','single']:
  if v in d['best']:tags[v]=d['best'][v]
 paths={}
 for tag in set(tags.values()):
  v,k=tag.split('/');paths[tag]=materialize(c,v,k,d['fit'][tag])
 assert sha(paths[d['selected']])==d['sha256']
 # Separate raw, initially aligned variants and the pre-polish candidate for ablation.
 for v in ['auto','single']:
  paths[v+'/initial']=src(c,v)
  paths[v+'/before_polish']=work(c,v)/'level50.ply'
  tags[v+'_initial']=v+'/initial';tags[v+'_before_polish']=v+'/before_polish'
 scores={}
 for k,p in paths.items():
  rows=observe(read(p),f,scale(c));scores[k]=dict(mean=means(rows),frames=rows)
 old=read(prev(c));new=read(dest/'mesh.ply')
 scenes=[make_scene(x) for x in [old,new]]
 pic=Image.new('RGB',(960,240*len(f['names'])),'#f3f5f6');draw=ImageDraw.Draw(pic)
 for i,mask in enumerate(f['mask'].astype(bool)):
  rays=rays_for(f['K'][i],f['w2c'][i],*mask.shape)
  hits=[np.isfinite(s.cast_rays(o3d.core.Tensor(rays),nthreads=2)['t_hit'].numpy().reshape(mask.shape)) for s in scenes]
  y,x=np.where(mask|hits[0]|hits[1]);pad=max(7,int(.08*max(np.ptp(x),np.ptp(y))))
  box=(max(0,x.min()-pad),max(0,y.min()-pad),min(mask.shape[1],x.max()+pad),min(mask.shape[0],y.max()+pad))
  for j,k in enumerate(['photo','previous','selected']):
   rgb=f['rgb'][i].copy()
   if j:
    rgb=(rgb*.63).astype('uint8');rgb[cv2.dilate(edge(mask).astype('uint8'),np.ones((3,3),'uint8'))>0]=[20,245,168];rgb[edge(hits[j-1])]=[255,98,51]
   im=Image.fromarray(rgb).crop(box);s=min(312/im.width,212/im.height)
   im=im.resize((max(1,round(im.width*s)),max(1,round(im.height*s))))
   pic.paste(im,(320*j+(320-im.width)//2,240*i+22))
   label=str(f['names'][i]) if not j else k+'   %.2f%%'%(100*scores[tags[k]]['frames'][i]['iou'])
   draw.text((320*j+9,240*i+4),label,fill='#173535')
 pic.save(dest/'overlays.jpg',quality=94)
 cost={}
 for v in ['auto','single']:
  info=load(gen(c)/v/'info.json')
  cost[v]={k:info.get(k) for k in ['views','cache_hit','inference_s','alignment_s','actual_inference_s','actual_alignment_s','input_sha256']}
  cost[v]['fit_seconds']=load(work(c,v)/'fit.json')[-1]['seconds']
 save(dest/'audit.json',dict(case=c,tags=tags,scores=scores,cost=cost,faces=len(new.faces),water=bool(new.is_watertight),old_water=bool(old.is_watertight),polish_s=load(work(c,'previous')/'fit.json')[-1]['seconds']))
 print(c,[(k,round(scores[tags[k]]['mean']['iou'],4)) for k in ['previous','polish','budget','selected']],flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:
  for c in sys.argv[1:]:evaluate_case(c)
 else:
  while not (P/'stop_queue').exists():
   for mark in (P/'selected').glob('*/ready'):
    if (mark.parent/'audit.json').exists() or (mark.parent/'audit_error').exists():continue
    try:evaluate_case(mark.parent.name)
    except Exception:
     import traceback
     traceback.print_exc();(mark.parent/'audit_error').touch()
   time.sleep(5)
