"""One unit-edge path10 example: exact spectral theory and a controlled entry path.

DR=1, DN=.4, supply=2. No change to the shared manuscript or figures.
Run remotely with one CPU; all ODE and full stability diagnostics are retained.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import time
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

HERE = Path(__file__).resolve().parent
P, DN = 10, .4
A = np.diag(np.ones(P-1), 1) + np.diag(np.ones(P-1), -1)
L = np.diag(A.sum(axis=1)) - A
EYE = np.eye(P)


def rhs(x, theta):
    n, r = x[:P], x[P:]
    production = r*n*n
    return np.r_[production-theta*n-DN*(L@n), 2-r-production-L@r]


def jac(x, theta):
    n, r = x[:P], x[P:]
    return np.block([[np.diag(2*r*n-theta)-DN*L, np.diag(n*n)],
                     [-np.diag(2*r*n), -np.diag(1+n*n)-L]])


def diagnostics(x, theta):
    eig = np.linalg.eigvals(jac(x, theta))
    return dict(residual=float(np.max(np.abs(rhs(x, theta)))),
                alpha=float(np.max(eig.real)),
                min_state=float(np.min(x)),
                mean_N=float(np.mean(x[:P])), max_N=float(np.max(x[:P])),
                contrast=float(np.ptp(x[:P])))


def theory():
    eigenvalues, vectors = np.linalg.eigh(L)
    rows = []
    for k, lam in enumerate(eigenvalues[1:], 1):
        cutoff = 1/(2+lam)
        theta = None
        if DN < cutoff:
            q = brentq(lambda q: 2*np.sqrt(1+q)*(lam-q)/
                       (lam*(2+q)*(2+q+lam))-DN, 0, lam, xtol=1e-15)
            theta = 2*np.sqrt(1+q)/(2+q)
        rows.append(dict(mode_index=k, eigenvalue=float(lam),
                         DN_cutoff=float(cutoff), theta_onset=theta))
    first = min((r for r in rows if r['theta_onset'] is not None),
                key=lambda r:r['theta_onset'])
    s = 1/np.sqrt(np.diag(np.linalg.inv(EYE+L)))
    capacities = np.array([np.linalg.eigvalsh(s[i]*np.outer(EYE[i], EYE[i])-DN*L)[-1]
                           for i in range(P)])
    def B(d):
        return np.max(s*np.diag(np.linalg.inv(EYE+d*L)))
    DC = brentq(lambda d:B(d)-1, 0, 1, xtol=1e-14)
    result = dict(model='Ndot=RN^2-theta*N-DN*L*N; Rdot=2-R-RN^2-L*R',
                  graph='path10', nodes=P, DN=DN, DR=1., unit_edge_weights=True,
                  node_numbering='1 through 10 in path order',
                  laplacian=L.tolist(), lambda2=float(eigenvalues[1]),
                  DN_T=float(1/(2+eigenvalues[1])), DN_C=float(DC),
                  modal_onsets=rows, first_onset=first,
                  support=s.tolist(), capacities=capacities.tolist(),
                  capacity_max=float(capacities.max()),
                  capacity_scope='single-core closure; not a global equilibrium bound')
    (HERE/'THEORY.json').write_text(json.dumps(result, indent=2))
    return result, vectors[:,first['mode_index']]


def run(args):
    theory_result, v = theory()
    # Fix the sign convention before using paired +/- spatial perturbations.
    v *= 1 if v[0] > 0 else -1
    onset = theory_result['first_onset']['theta_onset']
    lam = theory_result['first_onset']['eigenvalue']
    theta0 = onset + args.fraction*(1-onset)
    n0 = (1+np.sqrt(1-theta0**2))/theta0
    r0 = theta0/n0
    uniform = np.r_[np.full(P,n0), np.full(P,r0)]
    block = np.array([[theta0-DN*lam,n0*n0],[-2*theta0,-1-n0*n0-lam]])
    sigma = float(np.max(np.linalg.eigvals(block).real))
    beta = (sigma-theta0+DN*lam)/(n0*n0)
    rng = np.random.default_rng(args.seed)
    kick = args.sign*np.r_[v,beta*v] + .001*rng.normal(size=2*P)
    kick[:P] -= kick[:P].mean()
    kick[P:] -= kick[P:].mean()
    kick /= np.max(np.abs(kick/uniform))
    initial = uniform+args.epsilon*kick
    out = HERE/'results'/args.tag
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    flow, records, path = [], [], []

    def relax(x, theta, scale):
        elapsed = 0.
        horizon = max(2e4, 60/max(scale,1e-8))
        for j in range(12):
            duration = 200. if j == 0 else (1000. if j == 1 else horizon/8)
            def extinction(t,y):
                return np.max(y[:P])-1e-9
            extinction.direction=-1
            extinction.terminal=True
            sol = solve_ivp(lambda t,y:rhs(y,theta), (0,duration), x,
                            method=args.method, jac=lambda t,y:jac(y,theta),
                            rtol=args.rtol, atol=args.atol, events=extinction,
                            dense_output=True)
            flow.extend([theta,elapsed+float(t),*y.tolist()] for t,y in zip(sol.t,sol.y.T))
            x=sol.y[:,-1]
            end=float(sol.t[-1]); elapsed+=end
            diag=diagnostics(x,theta)
            tail=float(np.max(np.ptp(sol.sol(np.linspace(.8*end,end,21)),axis=1)))
            records.append(dict(theta=theta, elapsed=elapsed, duration=end,
                                solver_success=sol.success, solver_message=sol.message,
                                tail_variation=tail, **diag))
            if not sol.success:
                return x,'solver_failed',diag
            if sol.t_events[0].size or np.max(x[:P])<1e-9:
                return x,'extinct',diag
            if diag['residual']<1e-10 and diag['alpha']<-1e-8 and tail<1e-7:
                fixed=root(lambda y:rhs(y,theta), x, jac=lambda y:jac(y,theta),tol=1e-11)
                if np.max(np.abs(fixed.x-x))<1e-6 and diagnostics(fixed.x,theta)['residual']<1e-11:
                    x=fixed.x;diag=diagnostics(x,theta)
                return x,('pattern' if np.ptp(x[:P])>1e-5 else 'uniform'),diag
        return x,'unresolved',diag

    x,status,diag=relax(initial,theta0,sigma)
    entry_status=status;entry_state=x.copy()
    path.append(dict(theta=theta0,status=status,state=x.tolist(),**diag))
    if status=='pattern':
        target=1.002
        # Fine steps below the homogeneous fold; then continue beyond it.
        targets=np.r_[np.linspace(theta0,1.000002,81)[1:],np.linspace(1.000002,target,41)[1:]]
        for theta in targets:
            sol=root(lambda y:rhs(y,theta), x,jac=lambda y:jac(y,theta),tol=1e-11)
            y=sol.x;diagn=diagnostics(y,theta)
            if (diagn['residual']<1e-10 and diagn['alpha']<-1e-8 and
                diagn['min_state']>0 and np.max(np.abs(y-x))<.04):
                x=y;diag=diagn
            else:
                noise=rng.normal(size=2*P)
                noise[:P]-=noise[:P].mean();noise[P:]-=noise[P:].mean()
                x,status,diag=relax(x+1e-8*np.maximum(x,1e-5)*noise,float(theta),max(sigma,1e-5))
            path.append(dict(theta=float(theta),status=status,state=x.tolist(),**diag))
            if status!='pattern':
                break
    result=dict(tag=args.tag,settings=vars(args),theta_onset=onset,theta_entry=theta0,
                critical_lambda=lam,entry_growth_rate=sigma,initial=initial.tolist(),
                homogeneous_state=uniform.tolist(),entry_status=entry_status,
                entry_state=entry_state.tolist(),final_status=status,path=path,
                evasion_witness=bool(status=='pattern' and path[-1]['theta']>1),
                ode_records=records,seconds=time.monotonic()-started,
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'RESULT.json').write_text(json.dumps(result,indent=2))
    with (out/'TRAJECTORY.csv').open('w') as fh:
        writer=csv.writer(fh)
        writer.writerow(['theta','time_in_hold',*[f'N{i+1}' for i in range(P)],*[f'R{i+1}' for i in range(P)]])
        writer.writerows(flow)
    print(json.dumps({k:result[k] for k in ('tag','theta_onset','theta_entry','entry_growth_rate',
                                          'entry_status','final_status','evasion_witness','seconds')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    parser.add_argument('--fraction',type=float,default=.01)
    parser.add_argument('--epsilon',type=float,default=1e-6)
    parser.add_argument('--sign',type=int,default=1)
    parser.add_argument('--seed',type=int,default=20261103)
    parser.add_argument('--method',choices=['LSODA','Radau'],default='LSODA')
    parser.add_argument('--rtol',type=float,default=2e-10)
    parser.add_argument('--atol',type=float,default=2e-12)
    run(parser.parse_args())
