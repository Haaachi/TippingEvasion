"""Demographic, saturated-treatment SIS: full two-field network verification.

Local reaction family: Xiao et al. (2015), doi:10.1155/2015/745732.
Network diffusion, parameter witness and trajectories are our calculations.
State order: I[0:5], S[0:5]. No fixed patch population constraint.
"""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import scipy,json,hashlib,platform,time
OUT=Path(__file__).resolve().parent
PAR=dict(Lambda=2.,d=1.,delta=.1,gamma=.1,beta=2.,a=2.,DI=.01,DS=1.)
Lam,d,delta,gamma,beta,a,DI,DS=[PAR[k] for k in ['Lambda','d','delta','gamma','beta','a','DI','DS']]
A=np.zeros((5,5));A[0,1:]=A[1:,0]=1;L=np.diag(A.sum(1))-A;spec=np.linalg.eigvalsh(L)
B=beta*Lam/d-(d+delta+gamma);C=beta*(d+delta)/d
IH=(a*B-C)/(2*a*C);SH=(Lam-(d+delta)*IH)/d;rH=(a*B+C)**2/(4*a*C)
def local(z,r):
    i,s=z;t=r*i/(1+a*i);inc=beta*s*i
    return np.array([inc-(d+delta+gamma)*i-t,Lam-d*s-inc+gamma*i+t])
def local_jac(z,r):
    i,s=z;tp=r/(1+a*i)**2
    return np.array([[beta*s-(d+delta+gamma)-tp,beta*i],[-beta*s+gamma+tp,-d-beta*i]])
def uniform(r):
    i=(a*B-C+np.sqrt((a*B+C)**2-4*a*C*r))/(2*a*C)
    return np.array([i,(Lam-(d+delta)*i)/d])
def field(z,r):
    i,s=z[:5],z[5:];t=r*i/(1+a*i);inc=beta*s*i
    return np.r_[inc-(d+delta+gamma)*i-t-DI*L@i,Lam-d*s-inc+gamma*i+t-DS*L@s]
def jac(z,r):
    i,s=z[:5],z[5:];tp=r/(1+a*i)**2
    return np.block([[np.diag(beta*s-(d+delta+gamma)-tp)-DI*L,np.diag(beta*i)],
                     [np.diag(-beta*s+gamma+tp),np.diag(-d-beta*i)-DS*L]])
def ab(j):return float(np.linalg.eigvals(j).real.max())
def eig_record(j):
    e=np.linalg.eigvals(j);return [[float(v.real),float(v.imag)] for v in e]
def linear():
    rows=[]
    for ell in np.unique(np.round(spec[1:],10)):
        fn=lambda r:np.linalg.det(local_jac(uniform(r),r)-ell*np.diag([DI,DS]))
        rt=brentq(fn,.5,rH-1e-10,xtol=1e-13)
        rows.append(dict(r=rt,laplacian_eigenvalue=float(ell),
            local_spectrum=eig_record(local_jac(uniform(rt),rt)),
            mode_spectrum=eig_record(local_jac(uniform(rt),rt)-ell*np.diag([DI,DS])),
            determinant_crossing_slope=float((fn(rt+1e-6)-fn(rt-1e-6))/2e-6)))
    rows.sort(key=lambda x:x['r'])
    j=local_jac([IH,SH],rH);u,s,vh=np.linalg.svd(j);q=vh[-1];p=u[:,-1];p/=p@q
    t2=-2*a*rH/(1+a*IH)**3
    g2=2*beta*q[0]*q[1]-t2*q[0]**2
    coeff=float(.5*p@np.array([g2,-g2]));rp=float(p@np.array([-IH/(1+a*IH),IH/(1+a*IH)]))
    fold=dict(r=rH,I=IH,S=SH,residual=float(np.max(np.abs(local([IH,SH],rH)))),
        spectrum=eig_record(j),quadratic_coefficient=coeff,parameter_coefficient=rp)
    assert fold['residual']<1e-12 and abs(coeff)>1e-6 and abs(rp)>1e-6
    assert rows[0]['r']<rH and ab(local_jac(uniform(rows[0]['r']),rows[0]['r']))<0
    return dict(fold=fold,onsets=rows)
LINEAR=linear()
def run(step,epsilon,seed):
    started=time.time();rng=np.random.default_rng(seed);ii,ss=uniform(.5);x=np.r_[np.full(5,ii),np.full(5,ss)]
    history=[];first=None
    for r in np.r_[np.arange(.5,4.-1e-12,step),4.]:
        parent=x.copy()
        for sl in [slice(0,5),slice(5,10)]:
            kick=rng.uniform(-1,1,5);kick-=kick.mean();x[sl]+=epsilon*x[sl].min()*kick
        initial=x.copy();assert x.min()>0
        for chunk in range(80):
            sol=solve_ivp(lambda t,z:field(z,r),(0,2000),x,jac=lambda t,z:jac(z,r),method='BDF',rtol=1e-9,atol=1e-11,t_eval=[1990,2000])
            assert sol.success,sol.message
            x=sol.y[:,-1];res=float(np.abs(field(x,r)).max());tail=float(np.abs(sol.y[:,1]-sol.y[:,0]).max());eig=ab(jac(x,r))
            if res<1e-9 and tail<1e-8 and eig< -1e-9:break
        else:raise RuntimeError((r,res,tail,eig))
        amplitude=float(np.std(x[:5]))
        if amplitude>1e-4 and first is None:first=float(r)
        history.append(dict(r=float(r),parent=parent.tolist(),initial=initial.tolist(),state=x.tolist(),
            infected_amplitude=amplitude,residual=res,tail=tail,spectral_abscissa=eig,chunks=chunk+1))
    name=f'history_step{step:g}.json';(OUT/name).write_text(json.dumps(history,indent=2))
    eps=1e-6;eye=np.eye(10)
    fd=np.column_stack([(field(x+eps*eye[k],r)-field(x-eps*eye[k],r))/(2*eps) for k in range(10)])
    err=float(np.abs(fd-jac(x,r)).max())
    strict=solve_ivp(lambda t,z:field(z,r),(0,2000),x,method='Radau',rtol=1e-11,atol=1e-13)
    assert strict.success
    drift=float(np.abs(strict.y[:,-1]-x).max())
    # Direct patch-population budget identity, including unequal diffusion.
    budget=field(x,r)[:5]+field(x,r)[5:]-(Lam-d*x[5:]-(d+delta)*x[:5]-DS*L@x[5:]-DI*L@x[:5])
    good=bool(LINEAR['onsets'][0]['r']<=first<rH<r and first-LINEAR['onsets'][0]['r']<2*step and
              x.min()>0 and history[-1]['infected_amplitude']>1e-4 and history[-1]['spectral_abscissa']<0 and
              err<1e-7 and drift<1e-7 and np.abs(budget).max()<1e-10)
    result=dict(step=step,epsilon=epsilon,seed=seed,samples=len(history),first_pattern=first,final=history[-1],
        history=name,history_sha256=hashlib.sha256((OUT/name).read_bytes()).hexdigest(),
        max_residual=max(h['residual'] for h in history),jacobian_fd_error=err,strict_Radau_final_drift=drift,
        patch_population_budget_error=float(np.abs(budget).max()),Turing_to_postfold_endemic_pattern=good,
        elapsed_seconds=time.time()-started)
    assert good,result
    print(json.dumps(result),flush=True);return result
if __name__=='__main__':
    result=dict(model='Two-field demographic SIS with saturated treatment',
        local_reaction_reference='Xiao, Zhang, Deng and Liu (2015), 10.1155/2015/745732',
        scope='Own network extension and numerical witness; not an empirical disease fit or a literature claim of network evasion.',
        parameters=PAR,adjacency=A.tolist(),laplacian=L.tolist(),linear=LINEAR,
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runs=[])
    for h,e in [(.01,1e-5),(.005,1e-6)]:
        result['runs'].append(run(h,e,20261105))
        (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2))
    result['all_checks_passed']=True
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2));print('ALL_CHECKS_PASSED',flush=True)
