from pathlib import Path
import numpy as np
from scipy.optimize import root
import json
ROOT=Path(__file__).resolve().parent
L=np.array([[4.,-3,-1],[-1,1,0],[-1,0,1]])
def fun(x,t,d):
 n=x[:3];r=x[3:];q=r*n*n
 return np.r_[q-t*n-d*L@n,2-r-q-L@r]
def jac(x,t,d):
 n=x[:3];r=x[3:]
 return np.block([[np.diag(2*r*n-t)-d*L,np.diag(n*n)],[-np.diag(2*r*n),-np.eye(3)-np.diag(n*n)-L]])
def bil(x,u,v):
 n=x[:3];r=x[3:];b=2*r*u[:3]*v[:3]+2*n*(u[:3]*v[3:]+u[3:]*v[:3]);return np.r_[b,-b]
def trilinear(u,v,w):
 b=2*(u[:3]*v[:3]*w[3:]+u[:3]*v[3:]*w[:3]+u[3:]*v[:3]*w[:3]);return np.r_[b,-b]
def null_data(x,t,d):
 J=jac(x,t,d);e,V=np.linalg.eig(J);k=np.argmin(abs(e));v=np.real(V[:,k]);v/=np.linalg.norm(v)
 if v[0]<0:v=-v
 e2,W=np.linalg.eig(J.T);p=np.real(W[:,np.argmin(abs(e2-e[k]))]);p/=p@v
 return float(e[k].real),v,p,e

def seed(d=.131,t=.9975):
 a=np.load(f'Computation/legacy/star_leaf_candidate_20261007/pressure_validation/du_{d:.6f}_s51001.npz');i=np.argmin(abs(a['theta']-t));z=a['state'][i];lo=np.argmin(z[1:5])+1;hi=[j for j in range(1,5) if j!=lo];return np.r_[z[0],np.mean(z[hi]),z[lo],z[5],np.mean(z[np.array(hi)+5]),z[lo+5]]

def fold(d,z):
 def res(z):
  x,t=z[:6],z[6];return np.r_[fun(x,t,d),null_data(x,t,d)[0]]
 ans=root(res,z,tol=1e-11);x,t=ans.x[:6],ans.x[6];lam,v,p,e=null_data(x,t,d)
 return ans,dict(d=d,t=t,state=x.tolist(),residual=float(np.max(abs(res(ans.x)))),quadratic=float(p@bil(x,v,v)),eig=[complex(a).__str__() for a in e])
if __name__=='__main__':
 z=np.r_[seed(),.9975]
 ans,row=fold(.131,z);print(ans.success,row,flush=True)
 rows=[row]
 for d in [.1309,.1308,.1307,.1306,.1305,.1304,.1303,.1302,.1301,.13]:
  ans,row=fold(d,ans.x);print(ans.success,row,flush=True);rows.append(row)
 (ROOT/'probe_folds.json').write_text(json.dumps(rows,indent=2))
 # cusp
 z=np.r_[rows[0]['state'],rows[0]['t'],.131]
 def cres(z):
  x,t,d=z[:6],z[6],z[7];lam,v,p,e=null_data(x,t,d);return np.r_[fun(x,t,d),lam,p@bil(x,v,v)]
 cu=root(cres,z,tol=1e-11);x,t,d=cu.x[:6],cu.x[6],cu.x[7];lam,v,p,e=null_data(x,t,d)
 J=jac(x,t,d);B=bil(x,v,v)
 aug=np.block([[J,v[:,None]],[p[None,:],np.zeros((1,1))]])
 h=np.linalg.solve(aug,np.r_[-B,0])[:6]
 c=float(p@(trilinear(v,v,v)+3*bil(x,v,h)))
 out=dict(success=bool(cu.success),message=cu.message,d=float(d),t=float(t),state=x.tolist(),residual=float(np.max(abs(cres(cu.x)))),quadratic=float(p@B),cubic=c,v=v.tolist(),p=p.tolist(),eig=[complex(a).__str__() for a in e])
 print('CUSP',out,flush=True);(ROOT/'cusp_probe.json').write_text(json.dumps(out,indent=2))
