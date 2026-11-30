"""Full-model equilibrium continuation around an observed RGG branch loss."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import json,time,argparse
from pathlib import Path
import numpy as np
from scipy.optimize import root
from scipy.linalg import eig
HERE=Path(__file__).resolve().parent
g=np.load(HERE/'network.npz');A=g['adjacency'].astype(float);P=len(A);L=np.diag(A.sum(1))-A;I=np.eye(P)
SEEDS=json.loads((HERE/'seeds.json').read_text())

def resources(n):return np.linalg.solve(I+L+np.diag(n*n),np.full(P,2.))
def field(n,t,d):return resources(n)*n*n-t*n-d*(L@n)
def jac(n,t,d):
 r=resources(n)
 return np.diag(2*r*n-t)-d*L-np.diag(n*n)@np.linalg.solve(I+L+np.diag(n*n),np.diag(2*n*r))
def full(n,t,d):
 r=resources(n)
 return np.block([[np.diag(2*r*n-t)-d*L,np.diag(n*n)],[-np.diag(2*r*n),-I-np.diag(n*n)-L]])
def tangent(z,d,prev=None):
 v=np.linalg.svd(np.column_stack((jac(z[:P],z[P],d),-z[:P])),full_matrices=True)[2][-1]
 if prev is not None and v@prev<0:v=-v
 return v/np.linalg.norm(v)
def record(z,d):
 n,t=z[:P],float(z[P]);r=resources(n);ev=np.linalg.eigvals(full(n,t,d))
 return dict(theta=t,DN=float(d),state=np.r_[n,r].tolist(),alpha=float(max(ev.real)),
             unstable=int(sum(ev.real>1e-7)),residual=float(max(abs(field(n,t,d)))),
             sources=(np.flatnonzero(r*n-t>1e-7)+1).tolist())
def fold(z,d):
 n,t=z[:P],z[P];ev,vr=np.linalg.eig(jac(n,t,d));v=vr[:,np.argmin(abs(ev))].real;v/=np.linalg.norm(v)
 def fun(q):return np.r_[field(q[:P],q[P],d),jac(q[:P],q[P],d)@q[P+1:],q[P+1:]@q[P+1:]-1]
 sol=root(fun,np.r_[n,t,v],tol=1e-10)
 res=float(max(abs(fun(sol.x)))); assert res<1e-8,('fold failed',res)
 zz=sol.x[:P+1];n,t=zz[:P],zz[P];r=resources(n)
 ev,vl,vr=eig(full(n,t,d),left=True,right=True);k=np.argmin(abs(ev));v=vr[:,k].real;v/=np.linalg.norm(v);w=vl[:,k].real;w/=w@v
 aa=float(w@np.r_[-n,np.zeros(P)]);q=2*r*v[:P]**2+4*n*v[:P]*v[P:];bb=float(.5*w@np.r_[q,-q])
 ans=record(zz,d);ans.update(augmented_residual=res,zero_abs=float(abs(ev[k])),zero_count=int(sum(abs(ev)<1e-6)),
    other_alpha=float(max(np.delete(ev,k).real)),a=aa,b=bb,v=v.tolist())
 return ans
def trace(name,z,orientation,d=.1,max_steps=2200,dsmax=.025):
 t0=time.time();v=tangent(z,d,orientation);rows=[record(z,d)];folds=[];ds=.006;stop='step limit';stable_after=0;seen_unstable=rows[-1]['alpha']>1e-7
 for k in range(max_steps):
  for retry in range(14):
   pred=z+ds*v
   fun=lambda q:np.r_[field(q[:P],q[P],d),v@(q-pred)]
   jf=lambda q:np.vstack((np.column_stack((jac(q[:P],q[P],d),-q[:P])),v))
   sol=root(fun,pred,jac=jf,tol=1e-10)
   if max(abs(fun(sol.x)))<1e-9 and np.linalg.norm(sol.x-pred)<1.8*ds and min(sol.x[:P])>-1e-8:break
   ds*=.5
  else:stop='corrector failed';break
  before=z.copy();oldv=v.copy();z=sol.x;v=tangent(z,d,oldv);row=record(z,d);rows.append(row)
  if oldv[-1]*v[-1]<0:
   try:
    f=fold((before+z)/2,d)
    if not folds or abs(f['theta']-folds[-1]['theta'])>1e-7:folds.append(f);print(name,'fold',f['theta'],f['sources'],f['other_alpha'],flush=True)
   except AssertionError as e:print(name,'fold refinement failed',str(e),flush=True)
  if row['alpha']>1e-7:seen_unstable=True;stable_after=0
  elif row['alpha']<-1e-7 and seen_unstable:stable_after+=1
  if stable_after>=60:stop='reached stable branch after unstable passage';break
  if not .85<z[P]<1.9:stop='theta bound';break
  if np.std(z[:P])<1e-5:stop='homogeneous';break
  if k%100==0:print(name,k,z[P],row['alpha'],row['sources'],flush=True)
  ds=min(dsmax,ds*1.15)
 out=dict(name=name,DN=d,rows=rows,folds=folds,stop=stop,seconds=time.time()-t0)
 (HERE/(name+'.json')).write_text(json.dumps(out));print(name,'DONE',len(rows),stop,flush=True)
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['trace','fold_scan']);args=p.parse_args()
 if args.mode=='trace':
  tail=SEEDS['alternative_tail'];a,b=tail
  za=np.r_[a['state'][:P],a['theta']];zb=np.r_[b['state'][:P],b['theta']]
  trace('alternative33_saddle',zb,zb-za)
  e=SEEDS['event'];z=np.r_[e['fold_state'][:P],e['theta_fold']];direction=np.r_[e['right_eigenvector_unit_full'][:P],0.]
  trace('incoming33_saddle',z,direction)
 if args.mode=='fold_scan':
  for direction in (-1,1):
   e=SEEDS['event'];z=np.r_[e['fold_state'][:P],e['theta_fold']];rows=[]
   for d in np.arange(.1,.025 if direction<0 else .181,direction*.001):
    try:f=fold(z,float(d))
    except AssertionError as ex:print('scan stop',d,str(ex),flush=True);break
    if np.linalg.norm(np.asarray(f['state'][:P])-z[:P])>.9:print('scan excessive step',d,flush=True);break
    rows.append(f);z=np.r_[f['state'][:P],f['theta']]
    print('foldscan',d,f['theta'],f['a'],f['b'],flush=True)
   (HERE/f'foldscan_{direction:+d}.json').write_text(json.dumps(rows))
if __name__=='__main__':main()
