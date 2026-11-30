"""Run the frozen arms; every arm retains the parent RNG stream and pressure grid."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,sys,hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'simulation'))
from frozen_exit_engine import run_exit
HERE=Path(__file__).resolve().parent

def job(args):
 route,arm,fraction=args
 plan=json.loads((HERE/'FROZEN_PLAN.json').read_text());r=next(x for x in plan['routes'] if x['id']==route)
 A=np.load(HERE/'network.npz')['adjacency'].astype(float);y=np.load(HERE/(route+'_input.npz'))['state'].copy()
 dose=fraction*r['dose_scale'];node=None
 if arm!='none':node=r['top_0based'] if arm=='rank1' else r['control_0based'];y[node]-=dose
 tag=f'{route}_{arm}_{fraction:g}';out=HERE/'results'/tag;out.mkdir(parents=True,exist_ok=True)
 protocol=dict(r['protocol']);protocol.update(max_wall_seconds=40.,max_steps_per_call=None)
 parent={'start_status':'unresolved','resume_same_pressure':True,'source':r['source_npz'],'source_index':r['source_index'],'intervention':{'arm':arm,'node_1based':None if node is None else node+1,'dose':dose,'fraction':fraction,'resources_unchanged':True}}
 for attempt in range(80):
  result=run_exit(A,.1,1,r['seed'],r['theta'],y,r['rng_state'],parent,protocol,out/'checkpoint.json')
  meta=result['metadata'];meta['intervention']=parent['intervention'];meta['plan_sha256']=hashlib.sha256((HERE/'FROZEN_PLAN.json').read_bytes()).hexdigest()
  (out/'RESULT.json').write_text(json.dumps(meta,indent=2));np.savez_compressed(out/'TRAJECTORY.npz',**result['arrays'])
  if not meta['resumable']:break
 z=result['arrays'];j=meta['last_accepted_living_index'];last=z['states'][j] if j is not None else y
 row={'tag':tag,'status':meta['status'],'endpoint':meta['endpoint_bracket'],'terminal_core_1based':int(np.argmax(last[36:]*last[:36]**2))+1,'seconds':meta['wall_seconds']}
 print(json.dumps(row),flush=True);return row
if __name__=='__main__':
 route=sys.argv[1];plan=json.loads((HERE/'FROZEN_PLAN.json').read_text())
 jobs=[(route,'none',0.)]+[(route,arm,d) for d in plan['doses_fraction_of_smaller_competitor'] for arm in ['rank1','lowrank']]
 with ProcessPoolExecutor(max_workers=2) as pool: rows=list(pool.map(job,jobs))
 (HERE/(route+'_RUN_SUMMARY.json')).write_text(json.dumps(rows,indent=2))
