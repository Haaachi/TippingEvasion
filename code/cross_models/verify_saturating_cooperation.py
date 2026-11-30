"""Independent full-reaction checks. No manuscript or historical result edits.

Run on Merlin with single-thread BLAS. Plant-pollinator screenshot is NOT
identified with either resource model tested here.
"""
from pathlib import Path
import json, hashlib, platform, time
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent
A = np.zeros((5, 5)); A[0, 1:] = 1; A[1:, 0] = 1
L = np.diag(A.sum(axis=1)) - A
LAM = np.linalg.eigvalsh(L)
DN, DR = .03, 1.

def abscissa(j):
    return float(np.max(np.linalg.eigvals(j).real))

class Saturation:
    def __init__(self, name, power, s, c, end):
        self.name, self.power, self.s, self.c, self.end = name, power, s, c, end
        self.nH = 1 / np.sqrt(c if power == 1 else s+c)
        self.thetaH = float(2*c/(s+2*np.sqrt(c)) if power == 1 else c/np.sqrt(s+c))
        self.rH = float(2/(1+self.h(self.nH)))

    def h(self, n):
        return self.c*n*n/(1+self.s*n**self.power)

    def hp(self, n):
        if self.power == 1:
            return self.c*n*(2+self.s*n)/(1+self.s*n)**2
        return 2*self.c*n/(1+self.s*n*n)**2

    def hpp(self, n):
        if self.power == 1:
            return 2*self.c/(1+self.s*n)**3
        return 2*self.c*(1-3*self.s*n*n)/(1+self.s*n*n)**3

    def uniform(self, theta):
        aa = theta*(self.c if self.power == 1 else self.s+self.c)
        bb = self.s*theta-2*self.c if self.power == 1 else -2*self.c
        n = (-bb+np.sqrt(bb*bb-4*aa*theta))/(2*aa)
        r = 2/(1+self.h(n))
        return float(n), float(r)

    def local_jac(self, n, r, theta):
        a, b = r*self.hp(n), self.h(n)
        return np.array([[a-theta, b], [-a, -1-b]])

    def field(self, z, theta):
        n, r = z[:5], z[5:]
        q = r*self.h(n)
        return np.r_[q-theta*n-DN*L@n, 2-r-q-DR*L@r]

    def jac(self, z, theta):
        n, r = z[:5], z[5:]
        a, b = r*self.hp(n), self.h(n)
        return np.block([[np.diag(a-theta)-DN*L, np.diag(b)],
                         [-np.diag(a), -np.diag(1+b)-DR*L]])

    def linear_checks(self):
        records=[]
        for lam in np.unique(np.round(LAM[1:], 10)):
            def determinant(t):
                n,r=self.uniform(t)
                return np.linalg.det(self.local_jac(n,r,t)-lam*np.diag([DN,DR]))
            grid=np.linspace(.2,self.thetaH*(1-1e-10),1501)
            vals=np.array([determinant(t) for t in grid])
            for k in np.where(vals[:-1]*vals[1:]<0)[0]:
                t=brentq(determinant,grid[k],grid[k+1],xtol=1e-14)
                n,r=self.uniform(t); j=self.local_jac(n,r,t)
                records.append(dict(theta=t,laplacian_eigenvalue=float(lam),
                    uniform_abscissa=abscissa(j),
                    mode_eigenvalues=np.linalg.eigvals(j-lam*np.diag([DN,DR])).tolist(),
                    crossing_slope=float((determinant(t+1e-7)-determinant(t-1e-7))/2e-7)))
        records.sort(key=lambda r:r['theta'])
        assert records and records[0]['uniform_abscissa']<0
        jf=self.local_jac(self.nH,self.rH,self.thetaH)
        u,_,vh=np.linalg.svd(jf); q=vh[-1]; w=u[:,-1]; w=w/(w@q)
        curvature=self.rH*self.hpp(self.nH)*q[0]**2+2*self.hp(self.nH)*q[0]*q[1]
        fold=dict(theta=self.thetaH,N=self.nH,R=self.rH,
                  eigenvalues=np.linalg.eigvals(jf).tolist(),
                  residual=float(np.max(np.abs([self.rH*self.h(self.nH)-self.thetaH*self.nH,
                                                2-self.rH-self.rH*self.h(self.nH)]))),
                  parameter_coefficient=float(w@np.array([-self.nH,0.])),
                  quadratic_coefficient=float(.5*w@np.array([curvature,-curvature])))
        assert fold['residual']<1e-12 and abs(fold['parameter_coefficient'])>1e-6 and abs(fold['quadratic_coefficient'])>1e-6
        return dict(fold=fold,onsets=records)

    def run(self, step, epsilon, seed, rtol=1e-9, atol=1e-11):
        rng=np.random.default_rng(seed); n,r=self.uniform(.2)
        x=np.r_[np.full(5,n),np.full(5,r)]; history=[]; first=None
        grid=np.r_[np.arange(.2,self.end-1e-12,step),self.end]
        started=time.time()
        for theta in grid:
            parent=x.copy()
            for sl in [slice(0,5),slice(5,10)]:
                e=rng.uniform(-1,1,5); e-=e.mean()
                x[sl]+=epsilon*np.min(x[sl])*e
            perturbed=x.copy()
            assert np.min(x)>0
            for chunk in range(60):
                sol=solve_ivp(lambda t,z:self.field(z,theta),(0,2000),x,
                    jac=lambda t,z:self.jac(z,theta),method='BDF',rtol=rtol,atol=atol,t_eval=[1990,2000])
                assert sol.success,sol.message
                x=sol.y[:,-1]
                residual=float(np.max(np.abs(self.field(x,theta))))
                tail=float(np.max(np.abs(sol.y[:,1]-sol.y[:,0])))
                eig=abscissa(self.jac(x,theta))
                if residual<1e-9 and tail<1e-8 and eig< -1e-9:break
            else:raise RuntimeError((self.name,theta,'not settled',residual,tail,eig))
            amp=float(np.std(x[:5])); patterned=amp>1e-4
            if patterned and first is None:first=float(theta)
            history.append(dict(theta=float(theta),parent_state=parent.tolist(),
                initial_state=perturbed.tolist(),state=x.tolist(),amplitude=amp,
                residual=residual,tail=tail,spectral_abscissa=eig,chunks=chunk+1))
        final=history[-1]; pth=OUT/f'{self.name}_step{step:g}_history.json'
        pth.write_text(json.dumps(history,indent=2))
        # Independent central-difference Jacobian and stricter re-relaxation.
        eps=1e-6; jf=np.column_stack([(self.field(x+eps*np.eye(10)[i],theta)-self.field(x-eps*np.eye(10)[i],theta))/(2*eps) for i in range(10)])
        err=float(np.max(np.abs(jf-self.jac(x,theta))))
        strict=solve_ivp(lambda t,z:self.field(z,theta),(0,2000),x,method='Radau',rtol=1e-11,atol=1e-13)
        assert strict.success
        drift=float(np.max(np.abs(strict.y[:,-1]-x)))
        linear=self.linear_checks()
        good=bool(first is not None and first<self.thetaH<self.end and
                  first>=linear['onsets'][0]['theta']-1e-9 and
                  first-linear['onsets'][0]['theta']<=2*step and
                  final['amplitude']>1e-4 and final['spectral_abscissa']<0 and
                  min(final['state'])>0 and err<1e-7 and drift<1e-7)
        summary=dict(model=self.name,parameters=dict(s=self.s,c=self.c,power=self.power,DN=DN,DR=DR),
            step=step,epsilon=epsilon,seed=seed,rtol=rtol,atol=atol,
            first_observed_pattern=first,local_fold=self.thetaH,
            linear=linear,final=final,samples=len(history),jacobian_fd_error=err,
            stricter_Radau_final_drift=drift,Turing_to_postfold_pattern=good,
            max_residual=max(h['residual'] for h in history),
            history_file=pth.name,history_sha256=hashlib.sha256(pth.read_bytes()).hexdigest(),
            elapsed_seconds=time.time()-started)
        assert good,summary
        print(json.dumps({k:v for k,v in summary.items() if k not in ('final','linear')}),flush=True)
        return summary

def sis_check():
    b1,b2=1.,3.; xH=(b2-b1)/(2*b2); muH=(b1+b2)**2/(4*b2)
    def f(x,mu):return b1*x*(1-x)+b2*x*x*(1-x)-mu*x
    def fp(x,mu):return b1-mu+2*(b2-b1)*x-3*b2*x*x
    mu=1.2; roots=np.roots([-b2,b2-b1,b1-mu]); high=float(max(roots))
    assert abs(f(xH,muH))<1e-12 and abs(fp(xH,muH))<1e-12
    out=dict(beta1=b1,beta2=b2,local_fold=dict(x=xH,mu=muH,f=f(xH,muH),fx=fp(xH,muH),
        fmu=-xH,fxx=2*(b2-b1)-6*b2*xH),
        bistable_example=dict(mu=mu,positive_roots=roots.tolist(),
            disease_free_growth=fp(0.,mu),high_state_growth=fp(high,mu),
            diffusion_mode_growth=(fp(high,mu)-DN*LAM).tolist()),
        theorem='For scalar identical reaction and ordinary diffusion, sigma(lambda)=fprime-D*lambda. For mu>muH, sum(x)dot <= -(mu-muH)sum(x); no positive stationary pattern exists.')
    mu=1.4; z0=np.array([.9,.2,.7,.1,.4]); times=np.linspace(0,200,401)
    sol=solve_ivp(lambda t,z:f(z,mu)-DN*L@z,(0,200),z0,method='BDF',rtol=1e-10,atol=1e-12,t_eval=times)
    assert sol.success
    bound=z0.sum()*np.exp(-(mu-muH)*times)
    violation=float(np.max(sol.y.sum(0)-bound))
    out['postfold_ODE']=dict(mu=mu,initial=z0.tolist(),final=sol.y[:,-1].tolist(),
        bound_violation=violation,max_final=float(np.max(np.abs(sol.y[:,-1]))))
    assert violation<1e-8 and out['postfold_ODE']['max_final']<1e-8
    np.savez_compressed(OUT/'sis_postfold_history.npz',times=times,states=sol.y,total_bound=bound)
    return out

if __name__=='__main__':
    report=dict(network='star5; hub degree4; leaves degree1; unit undirected edges',
        adjacency=A.tolist(),laplacian=L.tolist(),laplacian_eigenvalues=LAM.tolist(),
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runs=[],
        plant_pollinator_screenshot='Full equations not supplied or found. Not equated to resource models; no verification verdict.')
    models=[Saturation('per_capita_saturation',1,1.,((1+np.sqrt(3))/2)**2,1.15),
            Saturation('total_production_saturation',2,.5,1.,.9)]
    for model in models:
        for step,epsilon in [(.002,1e-5),(.001,1e-6)]:
            report['runs'].append(model.run(step,epsilon,20261105))
            (OUT/'RESULTS.json').write_text(json.dumps(report,indent=2))
    report['cooperative_SIS']=sis_check()
    report['all_checks_passed']=True
    (OUT/'RESULTS.json').write_text(json.dumps(report,indent=2))
    print('ALL_CHECKS_PASSED',flush=True)
