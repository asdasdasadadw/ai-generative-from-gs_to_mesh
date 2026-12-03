"""Second cohort. Identical selection and source revision, only the object IDs change."""
from fetch import P,get,N,fetch
import prepare,concurrent.futures,argparse
from pathlib import Path
extra={2:'lm_benchvise',12:'lm_holepuncher',13:'lm_iron'}
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--remote',type=Path,default=P.parent);args=a.parse_args()
 get('lm_models.zip',P/'lm_models.zip')
 get('lm_test_bop19.zip',P/'tail.bin',(N-2000000,N-1))
 with (P/'scene.zip').open('wb') as f:f.seek(N-2000000);f.write((P/'tail.bin').read_bytes())
 prepare.CASES.update(extra)
 with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,extra))
 for i in [13,12,2]:prepare.prepare(i,args.remote)
