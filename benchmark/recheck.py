"""Re-evaluate a delivered Y-up GLB against a normalized LINEMOD reference."""
import argparse,tempfile,json
from pathlib import Path
import trimesh,numpy as np
from evaluate_3d import run
a=argparse.ArgumentParser(description=__doc__);a.add_argument('case');a.add_argument('glb',type=Path);a.add_argument('--out',type=Path,required=True);x=a.parse_args()
if x.out.exists():raise FileExistsError(x.out)
m=trimesh.load(x.glb,force='mesh',process=False)
v=np.asarray(m.vertices)[:,[0,2,1]]*[1,-1,1]
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'world.ply'
 trimesh.Trimesh(v,m.faces,process=False).export(p)
 r=run(x.case,dict(delivered=p),50000)
 x.out.write_text(json.dumps(r,indent=2))
