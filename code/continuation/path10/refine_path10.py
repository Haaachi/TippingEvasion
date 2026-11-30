"""Certify the terminal local branch limit independently of the pressure grid."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,numpy as np
from scipy.optimize import root
from scipy.linalg import eig
from run import L,P,EYE,rhs,jac
HERE=Path(__file__).resolve().parent;D=.1

def res(n):return np.linalg.solve(EYE+L+np.diag(n*n),np.full(P,2.))
def field(n,t):return res(n)*n*n-t*n-D*L@n
def red(n,t):
 R=res(n);return np.diag(2*R*n-t)-D*L-np.diag(n*n)@np.linalg.solve(EYE+L+np.diag(n*n),np.diag(2*n*R))
def aug(z):
 n,t,v=z[:P],z[P],z[P+1:];return np.r_[field(n,t),red(n,t)@v,v@v-1]
allrows=[]
for tag in ['plus','minus']:
 data=json.loads((HERE/'results'/tag/'RESULT.json').read_text());alive=[r for r in data['path'] if r['status']=='pattern'];last=alive[-1];n=np.array(last['state'][:P]);t=last['theta']
 vv,v=eig(red(n,t));k=np.argmin(abs(vv));v=v[:,k].real;v/=np.linalg.norm(v)
 sol=root(aug,np.r_[n,t,v],tol=1e-11);residual=float(max(abs(aug(sol.x))));n,t=sol.x[:P],float(sol.x[P]);x=np.r_[n,res(n)]
 ev,vl,vr=eig(jac(x,t),left=True,right=True);k=np.argmin(abs(ev));v=vr[:,k].real;v/=np.linalg.norm(v);w=vl[:,k].real;w/=w@v
 a=float(w@np.r_[-n,np.zeros(P)]);q=2*res(n)*v[:P]**2+4*n*v[:P]*v[P:];b=float(.5*w@np.r_[q,-q]);near=[]
 for sign in [-1,1]:
  tt=t-1e-6;xx=root(lambda y:rhs(y,tt),x+sign*np.sqrt(abs(a/b)*1e-6)*v,jac=lambda y:jac(y,tt),tol=1e-11).x
  near.append({'theta':tt,'state':xx.tolist(),'residual':float(max(abs(rhs(xx,tt)))),'alpha':float(max(np.linalg.eigvals(jac(xx,tt)).real))})
 row=dict(tag=tag,theta_fold=t,state=x.tolist(),augmented_residual=residual,zero_abs=float(abs(ev[k])),other_alpha=float(max(np.delete(ev,k).real)),normal_form_a=a,normal_form_b=b,witnesses=near,last_stable_theta=last['theta'],first_extinct_theta=data['path'][-1]['theta'],evasion_witness=any(r['theta']>1 for r in alive),entry_theta=data['theta_entry'],onset_theta=data['theta_onset'])
 assert residual<1e-8 and abs(ev[k])<1e-7 and row['other_alpha']<0
 assert min(r['alpha'] for r in near)<0<max(r['alpha'] for r in near)
 allrows.append(row)
(HERE/'FOLDS.json').write_text(json.dumps(allrows,indent=2));print(json.dumps([{k:r[k] for k in ['tag','theta_fold','other_alpha','augmented_residual','evasion_witness']} for r in allrows]))
