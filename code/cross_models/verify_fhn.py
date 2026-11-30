
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import scipy,json,time,sys
out=Path(__file__).parent
L=np.array([[1.,-1.],[-1.,1.]])
F=1/9;Du=F;Dv=.001

def gs(x,k):
 v=x[:2];u=x[2:];q=u*v*v
 return np.r_[q-(F+k)*v-Dv*L@v,F*(1-u)-q-Du*L@u]
def jgs(x,k):
 v=x[:2];u=x[2:]
 return np.block([[np.diag(2*u*v-F-k)-Dv*L,np.diag(v*v)],[-np.diag(2*u*v),-np.diag(F+v*v)-Du*L]])
def ugs(k):
 s=F+k;u=(1-np.sqrt(1-4*s*s/F))/2;v=s/u
 return np.array([v,v,u,u])
kH=np.sqrt(F)/2-F

def detgs(k):
 v,_,u,_=ugs(k)
 return np.linalg.det([[2*u*v-F-k-2*Dv,v*v],[-2*u*v,-F-v*v-2*Du]])
kT=brentq(detgs,0,kH-1e-12)
a=0.;b=2.;tau=1.;Dn=.001;Dw=1.
def fhn(x,I):
 v=x[:2];w=x[2:]
 return np.r_[v-v**3/3-w+I-Dn*L@v,(v+a-b*w)/tau-Dw*L@w]
def jfhn(x,I):
 v=x[:2]
 return np.block([[np.diag(1-v*v)-Dn*L,-np.eye(2)],[np.eye(2)/tau,-b*np.eye(2)/tau-Dw*L]])
IH=-2*(1-1/b)**1.5/3
vT=np.sqrt(1-2*Dn-1/(b+2*tau*Dw));IT=vT**3/3+(1/b-1)*vT
summary={'network':L.tolist(),'integrator':'BDF','rtol':1e-9,'atol':1e-11,'numpy':np.__version__,'scipy':scipy.__version__,'runs':[]}
for name,fun,jac,start,end,steps,x0,T,H,params in [
 ('GrayScott',gs,jgs,.02,2/27,[.001,.0005],ugs(.02),kT,kH,{'F':F,'Du':Du,'Dv':Dv}),
 ('FHN',fhn,jfhn,0.,-.3,[.002,.001],np.r_[np.ones(2)*np.sqrt(1.5),np.ones(2)*np.sqrt(1.5)/2],IT,IH,{'a':a,'b':b,'tau':tau,'Dv':Dn,'Dw':Dw})]:
 for rr,step in enumerate(steps):
  direction=np.sign(end-start); grid=np.r_[np.arange(start,end,direction*step),end]
  eps=10**(-5-rr);x=x0.copy();history=[];onset=None;started=time.time();max_chunks=0
  for index,p in enumerate(grid):
   kick=eps*(max(abs(x[0]),abs(x[1]),1e-2) if name=='GrayScott' else 1)
   x[:2]+=np.array([kick,-kick])
   if name=='GrayScott' and np.min(x)<0:raise RuntimeError('negative kick')
   for c in range(60):
    sol=solve_ivp(lambda t,z:fun(z,p),(0,2000),x,method='BDF',jac=lambda t,z:jac(z,p),rtol=1e-9,atol=1e-11,t_eval=[1990,2000])
    if not sol.success:raise RuntimeError(sol.message)
    x=sol.y[:,-1]
    res=float(np.max(np.abs(fun(x,p))));tail=float(np.max(np.abs(sol.y[:,-1]-sol.y[:,0])));ab=float(np.max(np.linalg.eigvals(jac(x,p)).real))
    if res<1e-9 and tail<1e-8 and ab < -1e-9:break
   else:raise RuntimeError((name,p,'not relaxed',res,tail,ab))
   max_chunks=max(max_chunks,c+1)
   amp=float(abs(x[0]-x[1])); patterned=amp>1e-3
   if patterned and onset is None:onset=float(p)
   history.append({'parameter':float(p),'state':x.tolist(),'amplitude':amp,'residual':res,'tail':tail,'spectral_abscissa':ab,'chunks':c+1})
  final=history[-1]
  verdict=bool(onset is not None and direction*(onset-T)>=-step and direction*(onset-H)<0 and direction*(end-H)>0 and final['amplitude']>1e-3 and final['spectral_abscissa']<0)
  result={'model':name,'parameters':params,'step':step,'kick':eps,'parameter_direction':'increasing' if direction>0 else 'decreasing','Turing_threshold':float(T),'homogeneous_fold':float(H),'first_accepted_pattern':onset,'final':final,'samples':len(grid),'max_chunks':max_chunks,'elapsed_seconds':time.time()-started,'Turing_to_postfold_pattern_observed':verdict}
  summary['runs'].append(result);(out/(name+'_'+str(rr)+'_history.json')).write_text(json.dumps(history,indent=2));(out/'RESULTS.json').write_text(json.dumps(summary,indent=2))
  print(json.dumps(result),flush=True)
assert all(x['Turing_to_postfold_pattern_observed'] for x in summary['runs'])
print('ALL_FOUR_RUNS_PASSED',flush=True)
