"""Package fit-only image evidence as a self-contained local page."""
from pathlib import Path
import base64,io,json
from PIL import Image
P=Path(__file__).resolve().parent
names=dict(zip('holdout7 bear books doll teapot vase ding sign lm_cat lm_cat_gs lm_duck lm_duck_gs lm_lamp lm_lamp_gs lm_iron_gs lm_holepuncher_gs lm_benchvise_gs'.split(),'米色玩偶 带翼玩偶 书封局部 长耳玩偶 茶壶 陶罐 青铜鼎 警示牌 猫·RGB-D 猫·GS 鸭·RGB-D 鸭·GS 灯·RGB-D 灯·GS 熨斗·GS 打孔器·GS 台钳·GS'.split()))
reasons=dict(cross_view_mask_conflict='不同相机的分割或深度互相冲突',elongated_sideways_one_sided='细长物体横卧，主要从同一侧拍摄，已旋正',incomplete_angular_coverage='缺少可信方向，省略相应输入',oblique_reference='至少一个方向的误差超过 43°',legacy_ring_nearest_four='旧版四图间距要求不满足，改用最接近的四个不同方向')
read=lambda p:json.loads(p.read_text())
def image(path):
 im=Image.open(path).convert('RGBA');im=im.crop(im.getchannel('A').getbbox());im.thumbnail((400,390),Image.Resampling.LANCZOS)
 bg=Image.new('RGB',(412,400),'#eef1ef');bg.paste(im,((412-im.width)//2,(400-im.height)//2),im)
 b=io.BytesIO();bg.save(b,format='JPEG',quality=92);return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
cases={}
for c,title in names.items():
 d=P/c;plan=read(d/'plan.json')
 if 'fixed' in plan['variants']:fixed=d/'fixed/views';old=plan['variants']['fixed']
 else:
  fixed=P/'previous/sign' if c=='sign' else P.parents[1]/'joint_mv/views'/c
  old=read(fixed/'manifest.json')['views']
 rows={}
 for source,where,data in [('旧版四图',fixed,old),('自动选图',d/'auto/views',plan['variants']['auto'])]:
  row={}
  for tag,v in data.items():
   row[tag]=dict(src=image(where/(tag+'.png')),frame=v['frame'],roll=round(v.get('roll_deg',v.get('rotation_ccw_deg',0)),1),error=round(plan['angles'][tag],1) if source=='自动选图' else None)
  rows[source]=row
 single=(plan if 'single' in plan['variants'] else read(d/'extra_plan.json'))['variants']['single']['front']
 rows['单图对照']={'front':dict(src=image(d/'single/views/front.png'),frame=single['frame'],roll=round(single['roll_deg'],1),error=None)}
 cases[c]=dict(title=title,reason='。'.join(reasons[k] for k in plan['reasons']) or '方向覆盖和观测一致性没有触发预检警告',rows=rows,single=single['frame'],flag=plan['retry_single'])
html='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>实际送入生成模型的参考视图</title>
<style>*{box-sizing:border-box}body{font:16px/1.65 system-ui;max-width:1050px;margin:auto;padding:24px 14px;background:#f7f8f5;color:#193430}h1{font-size:clamp(23px,4vw,38px)}button{font:inherit;font-size:14px;padding:6px 11px;border-radius:9px;background:white;border:1px solid #a6b6b0;margin:3px;cursor:pointer}button.on{background:#15594f;color:white}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}figure{margin:0;background:white;border-radius:12px;padding:9px}img,.empty{display:block;width:100%;aspect-ratio:1.03;border-radius:8px}.empty{display:grid;place-items:center;background:#eef1ef;color:#566}small{color:#4c6462}h2{font-size:19px;margin:18px 0 5px}.notice{padding:12px;background:#e0f2eb;border-radius:10px}@media(max-width:650px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}figure{font-size:14px}}</style>
<small>多视角生成　/　输入复核</small><h1>相机拍到了哪一面？</h1><nav id="buttons"></nav><main id="content"></main>
<p>图像来自实际生成输入，仅为展示裁去透明空白并缩放。正、左、后、右是模型条件标签。自动选图的角度表示实际相机与目标方向之间的夹角，越小越接近。正面由几何规则估计，未必对应物体的语义正面。两种方法可能采用不同的正面。</p>
<p>单图标记仅说明生成前的预检。后续是否采用该网格，还要看拟合质量。RGB-D 与 GS 各有猫、鸭、灯三组配对输入，它们对应同三件物体。熨斗、打孔器和台钳是另加的三件 GS 验证物体。</p>
<script>const D=DATA,keys={front:'正面',left:'左侧',back:'背面',right:'右侧'};
function show(c){if(!Object.hasOwn(D,c))c='holdout7';const d=D[c];document.getElementById('buttons').innerHTML=Object.entries(D).map(([k,v])=>'<button class="'+(k===c?'on':'')+'" data-case="'+k+'">'+v.title+'</button>').join('');
document.getElementById('content').innerHTML='<p class="notice">'+d.reason+'。'+(d.flag?'预检建议同时比较单图':'额外单图仅作对照')+'，使用 '+d.single+'。</p>'+Object.entries(d.rows).map(([n,imgs])=>'<h2>'+n+'</h2><div class="grid">'+Object.entries(n==='单图对照'?{front:'正面'}:keys).map(([k,t])=>{const v=imgs[k];return '<figure>'+(v?'<img alt="'+t+'" src="'+v.src+'"><b>'+t+'</b>　'+v.frame+'<br><small>图像旋转 '+v.roll+'°'+(v.error===null?'':'　方向偏差 '+v.error+'°')+'</small>':'<div class="empty">未选用</div>'+t)+'</figure>'}).join('')+'</div>').join('')}
document.onclick=e=>{if(e.target.dataset.case)location.hash=e.target.dataset.case};window.onhashchange=()=>show(location.hash.slice(1));show(location.hash.slice(1));</script></html>'''
(P/'选图对照.html').write_text(html.replace('DATA',json.dumps(cases,ensure_ascii=False)))
