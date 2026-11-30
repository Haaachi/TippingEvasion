"""Exact M=4 star reconnection certificates for p=3,2,1 high leaves.

No ODE integration. f=RN^2, h=2-R, D_R=1. Construct exact rational
scalar equilibrium surface P(x,u,v)=0 and d(x,u,v), locate stationary d.
Prove a unique critical root inside each stated 1e-12 box by interval
Krawczyk inclusion and a contraction bound. Rational interval derivatives
certify physical chart regularity and a Morse saddle with two folds opening
for d>d_A. Factor out the analytically guaranteed simple zero of the
quotient characteristic polynomial; interval Hurwitz minors certify all
noncritical quotient directions stable. Certify contrast block stability.

This proves at least three distinct local reconnection structures. It does
not count global roots or establish which structures any IVP reaches.
"""
from pathlib import Path
import sympy as sp, mpmath as mp, numpy as np, json
from scipy.linalg import eig
x,u,v=sp.symbols('x u v'); coords=(x,u,v)
M=4
OUT=Path(__file__).with_name('ALL_OCCUPANCY_ORGANIZERS_CHECK.json')
mp.mp.dps=70;mp.iv.dps=60
seeds={3:[1.4814248403465202,1.2823039248714587,.2406171385154475],2:[1.596087466747781,1.245877756589982,.2984255702469595],1:[1.6480175764251286,1.183434205289692,.33706899825711256]}

def interval(z):return mp.iv.mpf([str(z),str(z)])
def bounds(z):return [str(z.a),str(z.b)]
def max_abs(z):return max(abs(float(z.a)),abs(float(z.b)))
def interval_float_bounds(z):return [float(z.a),float(z.b)]
def matmul(A,B):return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
def det(A):
 n=len(A)
 if n==1:return A[0][0]
 return sum((-1)**j*A[0][j]*det([r[:j]+r[j+1:] for r in A[1:]]) for j in range(n))

def stability_certificate(Jiv, high, low,p,q):
 n=6; eye=[[interval(int(i==j)) for j in range(n)] for i in range(n)]
 B=eye; coeff=[]
 for k in range(1,n+1):
  JB=matmul(Jiv,B);c=-sum(JB[i][i] for i in range(n))/k;coeff.append(c)
  B=[[JB[i][j]+(c if i==j else 0) for j in range(n)] for i in range(n)]
 # true root has exact a6=0; monic quintic coefficients a1..a5
 cs=[interval(1)]+coeff[:5]
 H=[[cs[2*j-i+1] if 0<=2*j-i+1<=5 else interval(0) for j in range(5)] for i in range(5)]
 minors=[det([r[:k] for r in H[:k]]) for k in range(1,6)]
 blocks=[]
 for name,A,mult in [('high',high,p-1),('low',low,q-1)]:
  if mult>0:
   tr=A[0][0]+A[1][1];dd=det(A)
   blocks.append({'group':name,'multiplicity':mult,'trace':interval_float_bounds(tr),'determinant':interval_float_bounds(dd),'hurwitz':bool(tr.b<0 and dd.a>0)})
 return {'quintic_Hurwitz_leading_minors':[interval_float_bounds(t) for t in minors],'noncritical_group_Hurwitz':all(t.a>0 for t in minors),'transverse_blocks':blocks,'simple_zero_proved_by_quintic_constant_positive':bool(coeff[4].a>0)}

rows=[]
for p,seed in seeds.items():
 q=M-p;k=u+v;z=u*v;D=(2+u*u)*(2+v*v);Snum=2*M+p*v*v+q*u*u;Q=x*((1+M+x*x)*D-Snum);N=2*z*(2-z)*(M+2+x*x)
 P=(2*k*x*x+(M-1)*z*(2-z)*x-z*(2-z)*(p*u+q*v))*(M+2+x*x)-(2*(M+2)+(q+2)*u*u+(p+2)*v*v+u*u*v*v)*x**3
 d=N/Q;rh=2*(D+Snum)/((1+M+x*x)*D-Snum);theta=4*k*(M+2+x*x)/((1+M+x*x)*D-Snum)-d
 pg=[sp.diff(P,c) for c in coords]; dg=[sp.diff(d,c) for c in coords]
 G=[P,dg[1]*pg[0]-dg[0]*pg[1],dg[2]*pg[0]-dg[0]*pg[2]]
 GJ=sp.Matrix(G).jacobian(coords)
 phess=sp.hessian(P,coords);dhess=sp.hessian(d,coords);tg=[sp.diff(theta,c) for c in coords]
 surface_iv=sp.lambdify(coords,pg+dg+tg+list(phess)+list(dhess)+[Q,u-v,2-u*v], 'math', cse=True)
 gf=sp.lambdify(coords,G,'mpmath',cse=True); jf=sp.lambdify(coords,list(GJ),'mpmath',cse=True)
 root=mp.findroot(gf,tuple(mp.mpf(str(t)) for t in seed),tol=mp.mpf('1e-65'),maxsteps=100)
 rootlist=list(root);res=list(gf(*root));j0list=jf(*root);J0=mp.matrix([j0list[3*i:3*i+3] for i in range(3)]);C=J0**-1
 # lambdify math uses only exact integer and 1/2 constants; interval supports pure rational operations
 giv=sp.lambdify(coords,G,'math',cse=True); jiv=sp.lambdify(coords,list(GJ),'math',cse=True)
 r=mp.mpf('1e-12');X=[mp.iv.mpf([str(t-r),str(t+r)]) for t in root];X0=[interval(t) for t in root];dx=[xx-xx0 for xx,xx0 in zip(X,X0)]
 Jb=jiv(*X);Jb=[Jb[3*i:3*i+3] for i in range(3)];Ci=[[interval(C[i,j]) for j in range(3)] for i in range(3)]
 Cj=matmul(Ci,Jb);E=[[interval(int(i==j))-Cj[i][j] for j in range(3)] for i in range(3)]
 f0=giv(*X0);K=[X0[i]-sum(Ci[i][j]*f0[j] for j in range(3))+sum(E[i][j]*dx[j] for j in range(3)) for i in range(3)]
 included=all(K[i].a>X[i].a and K[i].b<X[i].b for i in range(3));norm=max(sum(max_abs(E[i][j]) for j in range(3)) for i in range(3))
 calc=sp.lambdify(coords,[d,theta,rh,(2+rh)/(2+u*u),(2+rh)/(2+v*v)],'mpmath',cse=True)
 ds,ts,rs,rH,rL=calc(*root);nums=np.array([float(root[0]),float(root[1]),float(root[2])]);ress=np.array([float(rs),float(rH),float(rL)]);dd=float(ds);tt=float(ts)
 Lq=np.array([[M,-p,-q],[-1,1,0],[-1,0,1.]])
 J=np.block([[np.diag(2*nums*ress-tt)-dd*Lq,np.diag(nums*nums)],[-np.diag(2*nums*ress),-np.eye(3)-np.diag(nums*nums)-Lq]])
 ev,V=np.linalg.eig(J);ix=np.argmin(abs(ev));rv=V[:,ix].real;rv=rv/np.linalg.norm(rv);rv*=np.sign(rv[0]);evl,W=np.linalg.eig(J.T);wv=W[:,np.argmin(abs(evl))].real;wv/=wv@rv
 Ft=np.r_[-nums,np.zeros(3)];Fd=np.r_[-Lq@nums,np.zeros(3)];Fxt=np.diag([-1.,-1.,-1.,0,0,0]);aug=np.block([[J,rv[:,None]],[wv[None,:],np.zeros((1,1))]]);ht=np.linalg.solve(aug,np.r_[-Ft,0])[:6]
 def bil(a,b):
  h=2*ress*a[:3]*b[:3]+2*nums*(a[:3]*b[3:]+a[3:]*b[:3]);return np.r_[h,-h]
 bxx=wv@bil(rv,rv);bxt=wv@(Fxt@rv+bil(rv,ht));btt=wv@(2*Fxt@ht+bil(ht,ht));ad=wv@Fd;beta=.5*bxx;gamma=.5*(btt-bxt*bxt/bxx)
 # Surface Hessian on P=0, with x=x(u,v). All steps are rational interval operations.
 surf=surface_iv(*X);pgb=surf[0:3];dgb=surf[3:6];tgb=surf[6:9];PH=[surf[9+3*i:12+3*i] for i in range(3)];DH=[surf[18+3*i:21+3*i] for i in range(3)]
 xg=[-pgb[i+1]/pgb[0] for i in range(2)]
 xh=[[-(PH[i+1][j+1]+PH[0][i+1]*xg[j]+PH[0][j+1]*xg[i]+PH[0][0]*xg[i]*xg[j])/pgb[0] for j in range(2)] for i in range(2)]
 hd=[[DH[i+1][j+1]+DH[0][i+1]*xg[j]+DH[0][j+1]*xg[i]+DH[0][0]*xg[i]*xg[j]+dgb[0]*xh[i][j] for j in range(2)] for i in range(2)]
 tg_surf=[tgb[i+1]+tgb[0]*xg[i] for i in range(2)];eta=[-tg_surf[1],tg_surf[0]];along=sum(eta[i]*hd[i][j]*eta[j] for i in range(2) for j in range(2));hdet=det(hd)
 saddle_cert={'P_x_interval':str(pgb[0]),'chart_regular':bool(pgb[0].a>0 or pgb[0].b<0),'Hessian_d_entries':[[str(t) for t in row] for row in hd],'Hessian_d_determinant':str(hdet),'Morse_saddle':bool(hdet.b<0),'theta_gradient': [str(t) for t in tg_surf],'theta_gradient_nonzero':any(t.a>0 or t.b<0 for t in tg_surf),'Hessian_d_along_constant_theta_tangent':str(along),'local_gap_for_d_greater':bool(along.b<0),'positive_domain':all(t.a>0 for t in surf[27:30]),'positive_domain_intervals_Q_u_minus_v_2_minus_uv':[str(t) for t in surf[27:30]]}
 # exact interval J reconstruction
 ivcalc=sp.lambdify(coords,[d,theta,rh,(2+rh)/(2+u*u),(2+rh)/(2+v*v)],'math',cse=True);di,ti,ri,rhi,rli=ivcalc(*X);ni=X;riarr=[ri,rhi,rli]
 Jiv=[[interval(0) for j in range(6)] for i in range(6)]
 for i in range(3):
  for j in range(3):
   Jiv[i][j]=(2*ni[i]*riarr[i]-ti if i==j else 0)-di*int(Lq[i,j]);Jiv[i+3][j+3]=(-1-ni[i]*ni[i] if i==j else 0)-int(Lq[i,j])
  Jiv[i][i+3]=ni[i]*ni[i];Jiv[i+3][i]=-2*ni[i]*riarr[i]
 saddle_cert['d_positive']=bool(di.a>0);saddle_cert['theta_positive']=bool(ti.a>0);saddle_cert['d_interval']=str(di);saddle_cert['theta_interval']=str(ti)
 def cb(i):return [[2*ni[i]*riarr[i]-ti-di,ni[i]*ni[i]],[-2*ni[i]*riarr[i],-2-ni[i]*ni[i]]]
 stab=stability_certificate(Jiv,cb(1),cb(2),p,q)
 row={'M_leaves':M,'p_high':p,'q_low':q,'coordinates_Nh_NH_NL':[str(t) for t in root],'d':str(ds),'theta':str(ts),'integer_coefficients_in_G_and_DG':all(a.q==1 for e in list(G)+list(GJ) for a in e.atoms(sp.Rational)),'state_NNN_RRR':[str(t) for t in list(root)+[rs,rH,rL]],'stationary_residual_max':str(max(abs(t) for t in res)),'saddle_certificate':saddle_cert,'krawczyk':{'precision_decimal_digits':60,'box_radius':str(r),'strict_inclusion':included,'contraction_infinity_bound':norm,'box_intervals_decimal':[str(z) for z in X],'image_intervals_decimal':[str(z) for z in K],'box_bounds':[interval_float_bounds(z) for z in X],'image_bounds':[interval_float_bounds(z) for z in K],'domain_denominators_positive':bool(X[0].a>0 and surf[27].a>0)},'stability_certificate':stab,'group_eigenvalues':[[float(e.real),float(e.imag)] for e in ev],'LS':{'A_d':float(ad),'gxx':float(bxx),'gxt':float(bxt),'gtt':float(btt),'beta_z2':float(beta),'gamma_theta2':float(gamma),'Hessian_det':float(bxx*btt-bxt*bxt),'gap_for_d_greater':bool(ad/gamma<0),'p_Ftheta':float(wv@Ft)}}
 rows.append(row);print(p,mp.nstr(ds,16),mp.nstr(ts,16),'Krawczyk',included,'saddle',saddle_cert['Morse_saddle'],'noncritical_Hurwitz',stab['noncritical_group_Hurwitz'],flush=True)
OUT.write_text(json.dumps({'date':'2026-10-28','method':'Exact scalar equilibrium surface, 70-digit roots, rational interval Krawczyk inclusion, Morse-saddle interval certificate, noncritical Hurwitz interval certificate; no ODE','source':'derivations/audit/equilibrium_surface.py equations, independently simplified P and d; script derivations/bifurcation/all_occupancy_organizers_check.py','notation':'M leaves; p high leaves, q=M-p low leaves; x=N_h,u=N_H,v=N_L; s=1; f=RN^2,h=2-R','equations':{'P':'[2(u+v)x^2+(M-1)uv(2-uv)x-uv(2-uv)(pu+qv)](M+2+x^2)-[2(M+2)+(q+2)u^2+(p+2)v^2+u^2v^2]x^3','d':'2uv(2-uv)(M+2+x^2)/{x[(M+1+x^2)(2+u^2)(2+v^2)-2M-pv^2-qu^2]}','stationary':'P=0, d_u P_x-d_x P_u=0, d_v P_x-d_x P_v=0'},'rows':rows,'scope':'Certifies at least three distinct local Morse-saddle branch reconnections and full stability of their noncritical directions, not global organizer uniqueness or actual uniform-start basin accessibility.'},indent=2))
