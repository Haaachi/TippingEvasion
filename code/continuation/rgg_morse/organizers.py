"""Locate candidate codimension-two organizers from the tracked fold family."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,numpy as np
from scipy.linalg import eig
from scipy.optimize import root
import trace as E
P=E.P;H=E.HERE
last=json.loads((H/'foldscan_+1.json').read_text())[-1]
n=np.array(last['state'][:P]);t=last['theta'];d=last['DN']
ev,vl,vr=eig(E.jac(n,t,d),left=True,right=True);k=np.argmin(abs(ev));v=vr[:,k].real;v/=np.linalg.norm(v);anchor=vl[:,k].real

def second(n,v):
 B=E.I+E.L+np.diag(n*n);r=E.resources(n)
 rp=np.linalg.solve(B,-2*n*v*r)
 rpp=np.linalg.solve(B,-2*v*v*r-4*n*v*rp)
 return rpp*n*n+4*rp*n*v+2*r*v*v

def properties(q):
 n,t,d,v=q[:P],q[P],q[P+1],q[P+2:];J=E.jac(n,t,d)
 ev,vl=eig(J,left=True,right=False);w=vl[:,np.argmin(abs(ev))].real
 if w@anchor<0:w=-w
 w/=np.linalg.norm(w)
 return n,t,d,v,J,w

def main():
 for kind in ('morse','cusp'):
  def fun(q):
   n,t,d,v,J,w=properties(q)
   extra=w@(-n) if kind=='morse' else w@second(n,v)
   return np.r_[E.field(n,t,d),J@v,v@v-1,extra]
  sol=root(fun,np.r_[n,t,d,v],tol=1e-10)
  nn,tt,dd,vv,J,w=properties(sol.x);res=float(max(abs(fun(sol.x))))
  out={'kind':kind,'success':bool(sol.success),'residual':res,'theta':float(tt),'DN':float(dd),'minimumN':float(min(nn)),
       'a_theta':float(w@(-nn)),'a_DN':float(w@(-E.L@nn)),'b_reduced':float(.5*w@second(nn,vv)),
       'state':np.r_[nn,E.resources(nn)].tolist(),'v_reduced':vv.tolist(),'w_reduced':w.tolist()}
  ev=np.linalg.eigvals(E.full(nn,tt,dd));kk=np.argmin(abs(ev));out.update(zero_abs=float(abs(ev[kk])),other_alpha=float(max(np.delete(ev,kk).real)))
  (H/f'organizer_{kind}.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k not in ['state','v_reduced','w_reduced']},flush=True)
if __name__=='__main__':main()
