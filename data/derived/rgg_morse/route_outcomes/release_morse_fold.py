"""Deterministic escape from the left fold in the exact D*+1e-8 slice."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import json,time,traceback
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
H=Path(__file__).resolve().parent
inp=json.loads((H/'release_input.json').read_text());A=np.array(inp['adjacency'],dtype=float);P=len(A);L=np.diag(A.sum(1))-A;I=np.eye(P);fold=inp['fold'];DN=fold['DN']
def rhs(y,t):
 n,r=y[:P],y[P:];q=r*n*n
 return np.r_[q-t*n-DN*(L@n),2-r-q-L@r]
def jac(y,t):
 n,r=y[:P],y[P:]
 return np.block([[np.diag(2*r*n-t)-DN*L,np.diag(n*n)],[-np.diag(2*r*n),-I-np.diag(n*n)-L]])
results=[]
try:
 for delta in (1e-6,1e-7,1e-8):
  started=time.time();t=fold['theta']+delta;y=np.array(fold['state']);elapsed=0.;history_t=[0.];history_y=[y.tolist()];done=False
  for span in (1000,3000,10000,30000,100000,300000,1000000,3000000,10000000):
   sol=solve_ivp(lambda t_,y:rhs(y,t),(elapsed,elapsed+span),y,jac=lambda t_,y:jac(y,t),method='BDF',rtol=1e-10,atol=1e-12)
   assert sol.success,sol.message
   history_t.extend(sol.t[1:].tolist());history_y.extend(sol.y[:,1:].T.tolist());elapsed+=span;y=sol.y[:,-1]
   residual=float(max(abs(rhs(y,t))))
   if residual<1e-10:
    q=root(lambda y:rhs(y,t),y,jac=lambda y:jac(y,t),tol=1e-11)
    alpha=float(max(np.linalg.eigvals(jac(q.x,t)).real))
    if max(abs(q.x-y))<1e-4 and max(abs(rhs(q.x,t)))<1e-10 and alpha<-1e-7:
     y=q.x;done=True;break
   print('progress',delta,elapsed,y[32],y[4],residual,flush=True)
  rr=dict(DN=DN,fold_theta=fold['theta'],theta=t,overshoot=delta,converged=done,state=y.tolist(),N33=float(y[32]),N5=float(y[4]),residual=float(max(abs(rhs(y,t)))),alpha=float(max(np.linalg.eigvals(jac(y,t)).real)),sources=(np.flatnonzero(y[P:]*y[:P]-t>1e-7)+1).tolist(),model_time=elapsed,wall_seconds=time.time()-started)
  results.append(rr)
  np.savez_compressed(H/f'transient_{delta:.0e}.npz',time=np.array(history_t),states=np.array(history_y),theta=t,DN=DN)
  (H/'release_results.json').write_text(json.dumps(results,indent=2))
  print('RESULT',{k:v for k,v in rr.items() if k!='state'},flush=True)
  assert done,'Did not converge'
 (H/'release.exit').write_text('0')
except Exception:
 traceback.print_exc();(H/'release.exit').write_text('1');raise
