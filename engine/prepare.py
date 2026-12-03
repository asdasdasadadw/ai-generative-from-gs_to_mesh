"""Prepare a generation candidate without any evaluation observations."""
from shared import *
import subprocess
c,v=sys.argv[1:3];o=work(c,v);o.mkdir(parents=True,exist_ok=True)
def run(name,*args):
 subprocess.run([os.environ['FIT_PY'],str(E/name),*args],check=True)
if not (o/'ready').exists():
 if v!='previous' and not (o/'transform.json').exists():run('align.py',c,v)
 run('warp.py',c,v)
