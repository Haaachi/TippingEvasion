"""Independent analytic-derivative check of the archived six-state star organizer."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parents[2]/'data/derived/manuscript_theory'
s=json.loads((HERE/'ORGANIZER_HIGH_PRECISION.json').read_text())
x=np.array(s['state'],float);d=float(s['d']);t=float(s['theta'])
n,r=x[:3],x[3:]
L=np.array([[4,-3,-1],[-1,1,0],[-1,0,1]],float)
F=np.r_[r*n*n-t*n-d*L@n,2-r-r*n*n-L@r]
J=np.block([[np.diag(2*r*n-t)-d*L,np.diag(n*n)],[-np.diag(2*r*n),-np.eye(3)-np.diag(n*n)-L]])
ev,V=np.linalg.eig(J);q=V[:,np.argmin(abs(ev))].real;q*=np.sign(q[0]);q/=np.linalg.norm(q)
ep,P=np.linalg.eig(J.T);p=P[:,np.argmin(abs(ep))].real;p/=p@q
Ft=np.r_[-n,np.zeros(3)];Fd=np.r_[-L@n,np.zeros(3)]
h=np.linalg.solve(np.block([[J,q[:,None]],[p[None,:],np.zeros((1,1))]]),np.r_[-Ft,0])[:6]
def hess(a,b):
 v=2*r*a[:3]*b[:3]+2*n*(a[:3]*b[3:]+a[3:]*b[:3])
 return np.r_[v,-v]
def xt(a):return np.r_[-a[:3],np.zeros(3)]
A=float(p@Fd);Bxx=float(p@hess(q,q));Bxt=float(p@(hess(q,h)+xt(q)));Btt=float(p@(hess(h,h)+2*xt(h)))
Hdet=Bxx*Btt-Bxt**2
Af=np.zeros((5,5));Af[0,1:]=1;Af[1:,0]=1;Lf=np.diag(Af.sum(1))-Af
nf=n[[0,1,1,1,2]];rf=r[[0,1,1,1,2]]
Jf=np.block([[np.diag(2*nf*rf-t)-d*Lf,np.diag(nf**2)],[-np.diag(2*nf*rf),-np.eye(5)-np.diag(nf**2)-Lf]])
ef=np.linalg.eigvals(Jf)
out=dict(D_A=d,theta_A=t,residual=float(abs(F).max()),q=q.tolist(),p=p.tolist(),h_theta=h.tolist(),
 pFtheta=float(p@Ft),pFD=A,Bxx=Bxx,Bxt=Bxt,Btt=Btt,Hessian_determinant=Hdet,
 gap_halfwidth_sqrt_coefficient=float(np.sqrt(2*A*Bxx/(-Hdet))),
 other_full_spectral_abscissa=float(np.delete(ef,np.argmin(abs(ef))).real.max()),
 full_spectrum=[[float(e.real),float(e.imag)] for e in ef],
 source='archived high-precision state; Jacobian and Hessian rebuilt analytically from the star equations')
assert abs(F).max()<1e-12 and abs(p@Ft)<1e-12 and Hdet<0 and A*Bxx>0
(HERE/'MORSE_COEFFICIENT_CHECK.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
