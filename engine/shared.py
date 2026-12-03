from pathlib import Path
import os,sys,json,hashlib,time,numpy as np,trimesh
P=Path(os.environ.get('ADAPT_ROOT',Path(__file__).resolve().parents[1])).resolve()
E=Path(__file__).resolve().parent
DEV='holdout7 bear books doll sign teapot ding vase'.split()
def load(p):return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.tmp'+str(os.getpid()));tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return trimesh.load(p,force='mesh',process=False)
def fit(c):return P/'inputs'/c/'clean.npz'
def scale(c):return load(P/'inputs'/c/'config.json')['scale']
def prev(c):return P/'previous'/c/'mesh.ply'
def src(c,v):return prev(c) if v=='previous' else P/'generation'/c/v/'full.ply'
def work(c,v):return P/'runs'/c/v
def raw(c):return P/'inputs'/c/'fit.npz'
def gen(c):return P/'generation'/c
def attach(target,link):
 link.parent.mkdir(parents=True,exist_ok=True)
 if link.is_symlink() and link.resolve()==target.resolve():return
 link.symlink_to(target.resolve())
