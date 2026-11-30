"""Check the general fold map against complete single-core closure equations.

These are algebraic identity checks, with no ODE or new network simulation.
The production exponent and replenishment nonlinearity change the core fold;
the graph and population-transport map are shared.
"""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import root

HERE=Path(__file__).resolve().parents[2]/'data/derived/manuscript_theory'
with np.load(HERE.parent/'rgg_paths/RGG_PATH_STATES.npz') as data:
    A = data['adjacency'].copy()
M = len(A)
L = np.diag(A.sum(1)) - A
eye = np.eye(M)
core = 33
e = eye[:, core]
G = np.linalg.inv(eye + L)
g = G[core, core]


def check(exponent, resource_cubic):
    def replenishment(R):
        return 2 - R - resource_cubic * R**3

    def hprime(R):
        return -1 - 3 * resource_cubic * R**2

    def resource(q):
        R0 = 2 - G[:, core] * q
        answer = root(lambda R: replenishment(R) - L @ R - q*e, R0,
                      jac=lambda R: np.diag(hprime(R)) - L,
                      options={'xtol': 1e-11})
        R = answer.x
        assert np.max(np.abs(replenishment(R)-L@R-q*e)) < 1e-9
        return R

    def reduced(log_q_chi):
        q, chi = np.exp(log_q_chi)
        R = resource(q)
        N = chi*q
        p_N = exponent*R[core]*N**(exponent-1)
        p_R = N**exponent
        d_R = -np.linalg.solve(L-np.diag(hprime(R)), e)[core]
        return [R[core]*N**exponent-q, p_N*chi+p_R*d_R-1]

    N0 = ((exponent-1)/g)**(1/exponent)
    k0 = 2/exponent*N0**(exponent-1)
    q0 = k0*N0
    answer = root(reduced, np.log([q0, 1/k0]), options={'xtol':1e-11})
    q, chi = np.exp(answer.x)
    assert np.max(np.abs(reduced(answer.x))) < 1e-9
    R = resource(q)
    kappa0 = 1/chi
    Ncore = chi*q
    KR = L-np.diag(hprime(R))
    Rp = -np.linalg.solve(KR,e)
    Rpp = np.linalg.solve(KR,-6*resource_cubic*R*Rp**2)
    phi_qq = (Rpp[core]*Ncore**exponent
              +2*Rp[core]*exponent*chi*Ncore**(exponent-1)
              +R[core]*exponent*(exponent-1)*chi**2*Ncore**(exponent-2))
    phi_chi = R[core]*exponent*q*Ncore**(exponent-1)
    assert abs(phi_qq)>1e-6 and abs(phi_chi)>1e-6
    if resource_cubic==0:
        assert abs(kappa0-2/exponent*((exponent-1)/g)**((exponent-1)/exponent))<1e-9
    rows = []
    for DN in [0., .05, .2, .35]:
        B = kappa0*np.outer(e,e)-DN*L
        kappa = np.linalg.eigvalsh(B)[-1]
        N = q*np.linalg.solve(kappa*eye+DN*L, e)
        P = R[core]*N[core]**exponent
        residual = np.r_[P*e-kappa*N-DN*L@N,
                         replenishment(R)-L@R-P*e]
        P_N = exponent*R[core]*N[core]**(exponent-1)
        P_R = N[core]**exponent
        E = np.outer(e,e)
        J = np.block([[P_N*E-kappa*eye-DN*L, P_R*E],
                      [-P_N*E, np.diag(hprime(R))-L-P_R*E]])
        vals = np.linalg.eigvals(J)
        order = np.argsort(np.abs(vals))
        rows.append(dict(DN=DN, kappa=float(kappa),
                         full_equilibrium_residual=float(np.max(abs(residual))),
                         null_eigenvalue_abs=float(abs(vals[order[0]])),
                         next_eigenvalue_abs=float(abs(vals[order[1]])),
                         other_spectral_abscissa=float(max(vals[order[1:]].real)),
                         core_population=float(N[core]),
                         min_population=float(N.min()), min_resource=float(R.min())))
    assert max(r['full_equilibrium_residual'] for r in rows) < 1e-9
    assert max(r['null_eigenvalue_abs'] for r in rows) < 1e-8
    assert max(abs(r['core_population']-chi*q) for r in rows) < 1e-10
    return dict(production_exponent=exponent, resource_cubic=resource_cubic,
                zero_dispersal_fold=float(kappa0), production_at_fold=float(q),
                chi_at_fold=float(chi), phi_qq=float(phi_qq),
                phi_chi=float(phi_chi), checks=rows)


if __name__ == '__main__':
    result={'scope':'Single-core closure; complete algebraic states and Jacobians. '
                     'Not a new full-reaction robustness campaign.',
            'network':'Existing unweighted RGG36', 'core_one_based':core+1,
            'cases':[check(p,a) for p,a in [(2,0.),(3,0.),(2,.2),(3,.2)]]}
    (HERE/'GENERAL_TRANSPORT_MAP_CHECK.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))
    for case in result['cases']:
        print(json.dumps({k:case[k] for k in ['production_exponent','resource_cubic','zero_dispersal_fold']}
                         | {'maximum_residual':max(r['full_equilibrium_residual'] for r in case['checks']),
                            'maximum_null_eigenvalue':max(r['null_eigenvalue_abs'] for r in case['checks'])}))
