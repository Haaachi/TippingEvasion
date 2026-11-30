import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time,traceback
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
H=Path(__file__).resolve().parent;z=json.loads((H/'route_input.json').read_text());A=np.array(z['adjacency'],dtype=float);P=len(A);L=np.diag(A.sum(1))-A;I=np.eye(P);d=z['start']['DN']
def rhs(y,t):
 n,r=y[:P],y[P:];q=r*n*n
 return np.r_[q-t*n-d*(L@n),2-r-q-L@r]
def jac(y,t):
 n,r=y[:P],y[P:]
 return np.block([[np.diag(2*r*n-t)-d*L,np.diag(n*n)],[-np.diag(2*r*n),-I-np.diag(n*n)-L]])
results=[]
try:
 for step in [1e-5,5e-6]:
  y=np.array(z['start']['state']);start=z['start']['theta'];rows=[]
  for t in np.r_[np.arange(start+step,1.2,step),1.2]:
   converged=False
   for span in [1000,10000,100000,1000000,10000000]:
    sol=solve_ivp(lambda _,y:rhs(y,t),(0,span),y,method='BDF',jac=lambda _,y:jac(y,t),rtol=1e-10,atol=1e-12);assert sol.success; y=sol.y[:,-1]
    if max(abs(rhs(y,t)))<1e-10:
     q=root(lambda y:rhs(y,t),y,jac=lambda y:jac(y,t),tol=1e-11)
     alpha=max(np.linalg.eigvals(jac(q.x,t)).real)
     if max(abs(q.x-y))<1e-4 and max(abs(rhs(q.x,t)))<1e-10 and alpha<-1e-7:y=q.x;converged=True;break
   assert converged,('not converged',t)
   rows.append(dict(theta=float(t),state=y.tolist(),alpha=float(alpha),residual=float(max(abs(rhs(y,t))))))
  r=dict(DN=d,step=step,theta=1.2,state=y.tolist(),N33=float(y[32]),N5=float(y[4]),sources=(np.flatnonzero(y[P:]*y[:P]-1.2>1e-7)+1).tolist(),rows=rows)
  results.append(r);(H/'left_route_results.json').write_text(json.dumps(results));print('RESULT',{k:v for k,v in r.items() if k not in ('rows','state')},flush=True)
 (H/'route.exit').write_text('0')
except Exception:
 traceback.print_exc();(H/'route.exit').write_text('1');raise
