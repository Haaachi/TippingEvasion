"""Bounded exact-quotient static boundary traces for Figure 3; no ODE.
M=4 leaves, p=3 equal high leaves +1 low leaf; DR=1.
"""
from probe import *
from scipy.optimize import root, linear_sum_assignment
from scipy.optimize._numdiff import approx_derivative

BASE=json.load(open(ROOT/'ORGANIZER.json'))
z0=np.r_[BASE['state'],BASE['theta'],BASE['d']]
def bh(x,t,d):
 n,r=x[1],x[4];return np.array([[2*r*n-t-d,n*n],[-2*r*n,-2-n*n]])
def expand(x):return np.r_[x[0],np.repeat(x[1],3),x[2],x[3],np.repeat(x[4],3),x[5]]
def fullJ(x,t,d):
 y=expand(x);n,r=y[:5],y[5:];LL=np.eye(5);LL[0,0]=4;LL[0,1:]=-1;LL[1:,0]=-1
 return np.block([[np.diag(2*r*n-t)-d*LL,np.diag(n*n)],[-np.diag(2*r*n),-np.eye(5)-np.diag(n*n)-LL]])
def info(z):
 x,t,d=z[:6],z[6],z[7];ge=np.linalg.eigvals(jac(x,t,d));he=np.linalg.eigvals(bh(x,t,d));fe=np.linalg.eigvals(fullJ(x,t,d));lam,v,p,e=null_data(x,t,d)
 parts=np.r_[ge,he,he];ii,jj=linear_sum_assignment(abs(fe[:,None]-parts[None,:]));nonzero=fe[abs(fe)>1e-6]
 return dict(DN=float(d),theta=float(t),N_h=float(x[0]),N_H=float(x[1]),N_L=float(x[2]),state=x.tolist(),residual=float(max(abs(fun(x,t,d)))),group_zero=float(lam),high_contrast_alpha=float(max(he.real)),high_contrast_det=float(np.linalg.det(bh(x,t,d))),full_zero_count=int(sum(abs(fe)<1e-6)),full_noncritical_alpha=float(max(nonzero.real)) if len(nonzero) else None,spectrum=[[float(e.real),float(e.imag)] for e in sorted(fe,key=lambda a:a.real)],block_match_error=float(max(abs(fe[ii]-parts[jj]))),quadratic=float(p@bil(x,v,v)),theta_transversality=float(p@np.r_[-x[:3],np.zeros(3)]),DN_transversality=float(p@np.r_[-L@x[:3],np.zeros(3)]))
def fold_res(z):return np.r_[fun(z[:6],z[6],z[7]),null_data(z[:6],z[6],z[7])[0]]

def trace_nh(direction):
 z=z0.copy();rows=[];step=.002;target=z[0]+direction*step;last=None
 while .35<target<2.35:
  def f(zz):return np.r_[fold_res(zz),zz[0]-target]
  guess=z.copy();guess[0]=target
  if last is not None:guess=z+(z-last)*step/max(abs(z[0]-last[0]),1e-12)
  ans=root(f,guess,tol=2e-11);err=float(max(abs(f(ans.x))))
  if err>2e-8:
   step*=.5
   if step<1e-5:rows.append({'failed_at_target_Nh':float(target),'residual':err});break
   target=z[0]+direction*step;continue
  last=z.copy();z=ans.x
  if not (0<z[7]<.5 and .6<z[6]<1.5 and z[1]>z[2]>0 and min(z[3:6])>0):break
  row=info(z);row['curve_kind']='group_fold';rows.append(row)
  if (z[7]<.117 or z[7]>.149) and len(rows)>10:break
  target=z[0]+direction*step
 return rows

lower=trace_nh(-1);upper=trace_nh(1)
allfold=list(reversed(lower))+[dict(info(z0),curve_kind='group_fold')]+upper
(ROOT/'figure3_boundary_group_fold.json').write_text(json.dumps(allfold,indent=2))
print('foldcount',len(allfold),'endpoints',[(q.get('DN'),q.get('theta'),q.get('N_h')) for q in [allfold[0],allfold[-1]]],flush=True)
# Exact high-leaf contrast boundary, continuing the high-hub sheet across d.
old=json.load(open(ROOT/'LEAF_CONTRAST_EVENTS.json'))[0]
zs=np.r_[old['state'],old['theta']]
def split_solve(d,seedz):
 def ff(z):return np.r_[fun(z[:6],z[6],d),np.linalg.det(bh(z[:6],z[6],d))]
 ans=root(ff,seedz,tol=2e-11);return ans,float(max(abs(ff(ans.x))))
lowpart=[];highpart=[]
for dest,grid in [(lowpart,np.arange(.13,.1199,-.0001)),(highpart,np.arange(.1301,.14511,.0001))]:
 z=zs.copy()
 for d in grid:
  ans,err=split_solve(float(d),z)
  if err>1e-8:dest.append({'failed_DN':float(d),'residual':err});break
  z=ans.x
  if min(z[:6])<0 or z[1]<z[2]:break
  row=info(np.r_[z,d]);row['curve_kind']='high_leaf_contrast';dest.append(row)
split=list(reversed(lowpart))+highpart
(ROOT/'figure3_boundary_high_contrast.json').write_text(json.dumps(split,indent=2))
print('splitcount',len(split),'endpoints',[(q.get('DN'),q.get('theta'),q.get('N_h')) for q in [split[0],split[-1]]],flush=True)

# Locate fold/transverse simultaneous critical point from near-zero contrast fold.
valid=[r for r in allfold if 'state' in r];guess=min(valid,key=lambda r:abs(r['high_contrast_alpha']))
def simultaneous(z):return np.r_[fun(z[:6],z[6],z[7]),null_data(z[:6],z[6],z[7])[0],np.linalg.det(bh(z[:6],z[6],z[7]))]
a=root(simultaneous,np.r_[guess['state'],guess['theta'],guess['DN']],tol=1e-11)
intersection=info(a.x);intersection.update(type='group_fold_and_S3_contrast',success=bool(max(abs(simultaneous(a.x)))<1e-8),critical_residual=float(max(abs(simultaneous(a.x)))))
# Reverify cusp; mode in quotient remains simple even if transverse repeats elsewhere.
oldc=json.load(open(ROOT/'cusp_probe.json'))
def cusp_res(z):
 x,t,d=z[:6],z[6],z[7];lam,v,p,e=null_data(x,t,d);return np.r_[fun(x,t,d),lam,p@bil(x,v,v)]
c=root(cusp_res,np.r_[oldc['state'],oldc['t'],oldc['d']],tol=2e-11)
cusp=info(c.x);cusp.update(type='ordinary_cusp',success=bool(max(abs(cusp_res(c.x)))<1e-8),critical_residual=float(max(abs(cusp_res(c.x)))))
# Conditions for cusp: complementary h20 and parameter-unfolding matrix.
x,t,d=c.x[:6],c.x[6],c.x[7];J=jac(x,t,d);lam,v,p,e=null_data(x,t,d);B=bil(x,v,v);aug=np.block([[J,v[:,None]],[p[None,:],np.zeros((1,1))]])
h20=np.linalg.solve(aug,np.r_[-B,0])[:6];c3=float(p@(trilinear(v,v,v)+3*bil(x,v,h20)))
Ft=np.r_[-x[:3],np.zeros(3)];Fd=np.r_[-L@x[:3],np.zeros(3)];Fxt=np.diag([-1.,-1,-1,0,0,0]);Fxd=np.block([[-L,np.zeros((3,3))],[np.zeros((3,6))]])
mat=[]
for Fa,Fxa in [(Ft,Fxt),(Fd,Fxd)]:
 ha=np.linalg.solve(aug,np.r_[-Fa,0])[:6]
 mat.append([float(p@Fa),float(p@(Fxa@v+bil(x,v,ha)))])
unfold=np.array(mat).T;cusp.update(cubic=c3,parameter_unfolding_matrix=unfold.tolist(),parameter_unfolding_determinant=float(np.linalg.det(unfold)))
output={'organizer':dict(info(z0),type='transcritical_type_reconnection'), 'cusp':cusp,'fold_contrast_intersection':intersection,'new_ODE':False}
(ROOT/'figure3_boundary_special_points.json').write_text(json.dumps(output,indent=2))
print('SPECIAL',[(k,v['DN'],v['theta'],v['full_zero_count'],v['full_noncritical_alpha']) for k,v in output.items() if isinstance(v,dict)],flush=True)
