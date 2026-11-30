"""Static equilibrium/bifurcation computation only; no ODE integration.
Exact 3+1 leaf quotient of S_{M+1}; base M=4. Reproduce with local scipy/mpmath.
"""
from probe import *
from scipy.optimize import root
import mpmath as mp
import csv

DSTAR=json.load(open(ROOT/'tangency_probe.json'))
x0=np.array(DSTAR['state']);t0=DSTAR['theta'];d0=DSTAR['d']

def leaf_block(x,t,d,idx=1):
 n,r=x[idx],x[idx+3];return np.array([[2*r*n-t-d,n*n],[-2*r*n,-1-n*n-1]])
def full_jac(x,t,d):
 n=np.array([x[0],x[1],x[1],x[1],x[2]]);r=np.array([x[3],x[4],x[4],x[4],x[5]])
 A=np.zeros((5,5));A[0,1:]=1;A[1:,0]=1;LL=np.diag(A.sum(1))-A
 return np.block([[np.diag(2*r*n-t)-d*LL,np.diag(n*n)],[-np.diag(2*r*n),-np.eye(5)-np.diag(n*n)-LL]])
def spectral(x,t,d):
 e=np.linalg.eigvals(jac(x,t,d));h=np.linalg.eigvals(leaf_block(x,t,d));full=np.linalg.eigvals(full_jac(x,t,d));expected=np.r_[e,h,h]
 from scipy.optimize import linear_sum_assignment
 cost=abs(full[:,None]-expected[None,:]);ii,jj=linear_sum_assignment(cost)
 return dict(group=[[float(v.real),float(v.imag)] for v in sorted(e,key=lambda a:a.real)],transverse_high=[[float(v.real),float(v.imag)] for v in sorted(h,key=lambda a:a.real)],full=[[float(v.real),float(v.imag)] for v in sorted(full,key=lambda a:a.real)],block_match_error=float(max(cost[ii,jj])),group_alpha=float(max(e.real)),full_alpha=float(max(full.real)))

# High-precision root of F=0, detJ=0, det(J with first column Ftheta)=0.
mp.mp.dps=65
Lm=mp.matrix([[4,-3,-1],[-1,1,0],[-1,0,1]])
def mp_res(*zz):
 x=mp.matrix(zz[:6]);t,d=zz[6:];n=x[:3,0];r=x[3:,0]
 f=mp.matrix(6,1);J=mp.matrix(6,6)
 Ln=Lm*n;Lr=Lm*r
 for i in range(3):
  q=r[i]*n[i]**2;f[i]=q-t*n[i]-d*Ln[i];f[i+3]=2-r[i]-q-Lr[i]
  for j in range(3):
   J[i,j]=(2*r[i]*n[i]-t if i==j else 0)-d*Lm[i,j]
   J[i,j+3]=n[i]**2 if i==j else 0
   J[i+3,j]=-2*r[i]*n[i] if i==j else 0
   J[i+3,j+3]=(-1-n[i]**2 if i==j else 0)-Lm[i,j]
 Jt=J.copy()
 for i in range(6):Jt[i,0]=-n[i] if i<3 else 0
 return tuple(f)+ (mp.det(J),mp.det(Jt))
hp=mp.findroot(mp_res,tuple(mp.mpf(str(a)) for a in np.r_[x0,t0,d0]),tol=mp.mpf('1e-58'),maxsteps=30)
HP=dict(d=mp.nstr(hp[7],60),theta=mp.nstr(hp[6],60),state=[mp.nstr(a,60) for a in hp[:6]],equations='F=0, detJ=0, det(J with column0=Ftheta)=0',max_residual=mp.nstr(max(abs(a) for a in mp_res(*hp)),10))
(ROOT/'ORGANIZER_HIGH_PRECISION.json').write_text(json.dumps(HP,indent=2))
print('HP',HP,flush=True)
x0=np.array([float(a) for a in hp[:6]]);t0=float(hp[6]);d0=float(hp[7]);DSTAR.update(state=x0.tolist(),d=d0,theta=t0)
lam,v,p,e=null_data(x0,t0,d0);J=jac(x0,t0,d0);Ft=np.r_[-x0[:3],np.zeros(3)];Fd=np.r_[-L@x0[:3],np.zeros(3)]
aug=np.block([[J,v[:,None]],[p[None,:],np.zeros((1,1))]])
ht=np.linalg.solve(aug,np.r_[-Ft,0])[:6];Fxt=np.diag([-1.,-1,-1,0,0,0])
a=float(p@Fd);axx=float(p@bil(x0,v,v));axt=float(p@(Fxt@v+bil(x0,v,ht)));att=float(p@(2*Fxt@ht+bil(x0,ht,ht)))
quad_theta=.5*(att-axt*axt/axx);quad_z=.5*axx;wedge=np.sqrt(-a/quad_theta)
DSTAR.update(spectrum=spectral(x0,t0,d0),normalization='||v||_2=1, v_h>0, p.v=1, p.h_theta=0; x=x0+xi*v+tau*h_theta+w, p.w=0',v=v.tolist(),p=p.tolist(),h_theta=ht.tolist(),normal_form=dict(A_d=a,B_xx=axx,B_xt=axt,B_tt=att,Hessian_determinant=float(axx*att-axt*axt),z_definition=f'z=xi+({axt/axx})*tau',z_square=quad_z,theta_square=quad_theta,fold_theta_sqrt_coefficient=float(wedge)),source='exact static 6D equations; high precision organizer root; spectra double precision')
(ROOT/'ORGANIZER.json').write_text(json.dumps(DSTAR,indent=2))

# Both folds born at the organizer, for positive delta d.
foldrows=[]
for delta in [1e-8,1e-7,1e-6,1e-5,1e-4,.131-d0,5e-4,1e-3]:
 d=d0+delta
 for sign in [-1,1]:
  tau=sign*wedge*np.sqrt(delta);xi=-axt/axx*tau
  guess=np.r_[x0+v*xi+ht*tau,t0+tau];ans,row=fold(d,guess)
  if row['residual']<1e-9:
   row['side']='lower' if sign<0 else 'upper';row['delta_d']=delta;row['predicted_theta']=float(t0+tau);row['spectrum']=spectral(np.array(row['state']),row['t'],d)
   lam,vf,pf,ee=null_data(np.array(row['state']),row['t'],d);row['theta_transversality']=float(pf@np.r_[-np.array(row['state'])[:3],np.zeros(3)])
  else:row.update(side='lower' if sign<0 else 'upper',delta_d=delta,failed=True)
  foldrows.append(row)
(ROOT/'FOLD_PAIR.json').write_text(json.dumps(foldrows,indent=2))
print('FOLDS',[(r['d'],r.get('side'),r['t'],r['residual']) for r in foldrows],flush=True)

# Fixed-theta branch scan in the physically relevant three-class state space.
# Includes local reconnection roots and separate low-hub receiving root.
scans=[]
for d in [.13,d0,.131]:
 previous=[]
 for theta in np.linspace(.990,1.010,161):
  tau=theta-t0
  seeds=[x0+ht*tau+amp*v for amp in [-.6,-.3,-.1,0,.1,.3,.6]]
  seeds+=previous
  seeds += [seed(.131,.998),seed(.13,1.0075)]
  roots=[]
  for guess in seeds:
   sol=root(lambda x:fun(x,theta,d),guess,jac=lambda x:jac(x,theta,d),tol=2e-11)
   if np.max(abs(fun(sol.x,theta,d)))>2e-9 or min(sol.x)<0 or sol.x[1]<sol.x[2]+.02 or max(sol.x[:3])>4:continue
   if any(np.linalg.norm(sol.x-y)<1e-5 for y in roots):continue
   roots.append(sol.x)
  roots.sort(key=lambda x:x[0]);previous=roots
  for idx,x in enumerate(roots):
   sp=spectral(x,theta,d)
   scans.append(dict(DN=d,theta=float(theta),N_h=float(x[0]),N_H=float(x[1]),N_L=float(x[2]),R_h=float(x[3]),R_H=float(x[4]),R_L=float(x[5]),group_alpha=sp['group_alpha'],full_alpha=sp['full_alpha'],transverse_alpha=max(a[0] for a in sp['transverse_high']),residual=float(max(abs(fun(x,theta,d))))))
with open(ROOT/'BRANCH_SCAN.csv','w') as f:
 writer=csv.DictWriter(f,fieldnames=list(scans[0]));writer.writeheader();writer.writerows(scans)
print('SCAN',len(scans),'maxres',max(r['residual'] for r in scans),flush=True)
# Representative postfold receiver and surviving high-core branch.
reps=[]
for d,theta in [(.13,1.0),(.13,1.008),(.131,.998),(.131,1.004),(.131,1.006)]:
 hits=[r for r in scans if abs(r['DN']-d)<1e-10 and abs(r['theta']-theta)<1e-7]
 reps.extend(hits)
(ROOT/'REPRESENTATIVE_STATES.json').write_text(json.dumps(reps,indent=2))
print('REPRESENTATIVES',[(r['DN'],r['theta'],r['N_h'],r['group_alpha'],r['full_alpha']) for r in reps],flush=True)
