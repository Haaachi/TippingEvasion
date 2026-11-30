from probe import *
import probe
from scipy.optimize import root
from scipy.optimize._numdiff import approx_derivative
z0=json.load(open(ROOT/'ORGANIZER.json'));start=np.r_[z0['state'],z0['theta'],z0['d']]
def Lof(M):return np.array([[M,-(M-1),-1],[-1,1,0],[-1,0,1]],float)
def res(z):
 x,t,d=z[:6],z[6],z[7];lam,v,p,e=null_data(x,t,d)
 return np.r_[fun(x,t,d),lam,p@np.r_[-x[:3],np.zeros(3)]]
results=[]
for target in [3,4,5,8]:
 z=start.copy();path=[]
 for M in np.linspace(4,target,int(abs(target-4)*10)+1):
  probe.L=Lof(M)
  ss=root(res,z,tol=1e-10)
  err=float(max(abs(res(ss.x))))
  if err>1e-8:print('FAIL',M,err,ss.message);path.append(dict(M=float(M),residual=err,failure=str(ss.message)));break
  z=ss.x;path.append(dict(M=float(M),d=float(z[7]),theta=float(z[6]),residual=err))
 x,t,d=z[:6],z[6],z[7];lam,v,p,e=null_data(x,t,d);J=jac(x,t,d);Ft=np.r_[-x[:3],np.zeros(3)]
 aug=np.block([[J,v[:,None]],[p[None,:],np.zeros((1,1))]]);ht=np.linalg.solve(aug,np.r_[-Ft,0])[:6];Fxt=np.diag([-1.,-1,-1,0,0,0]);Fd=np.r_[-probe.L@x[:3],np.zeros(3)]
 hxx=float(p@bil(x,v,v));hxt=float(p@(Fxt@v+bil(x,v,ht)));htt=float(p@(2*Fxt@ht+bil(x,ht,ht)))
 n,r=x[1],x[4];BH=np.array([[2*r*n-t-d,n*n],[-2*r*n,-2-n*n]]);ev=np.linalg.eigvals(BH)
 rr=dict(M_leaves=target,N_total=target+1,success=bool(err<1e-8 and abs(M-target)<1e-8),d=float(d),theta=float(t),state=x.tolist(),residual=err,group_eig=[[float(a.real),float(a.imag)] for a in e],high_leaf_contrast_eig=ev.real.tolist(),high_contrast_multiplicity=target-2,Fd=float(p@Fd),gxx=hxx,Hessian_det=hxx*htt-hxt*hxt,normal_form_theta2=.5*(htt-hxt*hxt/hxx),normal_form_amplitude2=.5*hxx,augmented_jacobian_singular_values=np.linalg.svd(approx_derivative(res,z),compute_uv=False).tolist(),homotopy_steps=path)
 results.append(rr);print(json.dumps({k:v for k,v in rr.items() if k!='homotopy_steps'}),flush=True)
(ROOT/'SIZE_ORGANIZERS.json').write_text(json.dumps(results,indent=2))
