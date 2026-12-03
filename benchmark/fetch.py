"""Fetch only LINEMOD scenes 6, 9, 14. Rebuild a sparse ZIP for selective extraction."""
from pathlib import Path
import zipfile,concurrent.futures,subprocess,json
P=Path(__file__).resolve().parent/'source';P.mkdir(exist_ok=True)
REV='750b2f78ed1093f789086b17ab43fe8517d51aed'
URL='https://huggingface.co/datasets/bop-benchmark/lm/resolve/'+REV+'/'
N=1677069087
def get(name,p,rg=None):
 if not p.exists():
  subprocess.run(['curl','-LfSs','--retry','3','--max-time','300',*(['--range',f'{rg[0]}-{rg[1]}'] if rg else []),URL+name,'-o',str(p)+'.part'],check=True)
  Path(str(p)+'.part').replace(p)
 if rg:assert p.stat().st_size==rg[1]-rg[0]+1
def fetch(i):
 z=zipfile.ZipFile(P/'scene.zip')
 files=[v for v in z.infolist() if v.filename.startswith(f'test/{i:06d}/')]
 lo=min(x.header_offset for x in files);hi=max(x.header_offset+x.compress_size+100 for x in files)
 p=P/f'{i}.bin';get('lm_test_bop19.zip',p,(lo,hi))
 with (P/'scene.zip').open('r+b') as f:f.seek(lo);f.write(p.read_bytes())
 z=zipfile.ZipFile(P/'scene.zip')
 for e in files[:3]:(P/f'{i}_{Path(e.filename).name}').write_bytes(z.read(e))
 print('ready',i,flush=True)
if __name__=='__main__':
 get('lm_models.zip',P/'lm_models.zip')
 get('lm_test_bop19.zip',P/'tail.bin',(N-2000000,N-1))
 with (P/'scene.zip').open('wb') as f:f.seek(N-2000000);f.write((P/'tail.bin').read_bytes())
 with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,[6,9,14]))
