"""Check the small-dispersal expansion of a full-model singleton fold.

This solves equilibrium/fold equations. No ODE or robustness campaign is run.
The graph inputs are the existing RGG36 and the manuscript's five-node star.
"""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import root

HERE=Path(__file__).resolve().parents[2]/'data/derived/manuscript_theory'


def check(A, core, name):
    M = len(A)
    L = np.diag(A.sum(1))-A
    I = np.eye(M)
    e = I[:, core]
    G = np.linalg.inv(I+L)
    s = G[core, core]**(-0.5)
    Rzero = 2-s*s*G[:, core]
    background_loading = np.dot(G[core]*A[core], Rzero)
    correction = 0.5*s*background_loading
    coefficient = A[core].sum()/s-correction

    def state_jac(N, theta, D):
        K = I+L+np.diag(N*N)
        R = np.linalg.solve(K, 2*np.ones(M))
        F = R*N*N-theta*N-D*L@N
        J = np.diag(2*R*N-theta)-D*L
        J -= 2*(N*N)[:, None]*np.linalg.solve(K, np.diag(R*N))
        return R, F, J

    rows = []
    previous = np.r_[s*e, s, e]
    for D in [0., 0.0005, 0.001, 0.002, 0.004]:
        def folded(y):
            N, theta, v = y[:M], y[M], y[M+1:]
            R, F, J = state_jac(N, theta, D)
            return np.r_[F, J@v, np.dot(v, v)-1]
        answer = root(folded, previous, method='hybr', options={'xtol':1e-11})
        residual = np.max(np.abs(folded(answer.x)))
        assert residual < 1e-9, (name, D, answer.message, residual)
        N, theta = answer.x[:M], answer.x[M]
        R, _, J = state_jac(N, theta, D)
        fullJ = np.block([[np.diag(2*R*N-theta)-D*L, np.diag(N*N)],
                          [-np.diag(2*R*N), -I-L-np.diag(N*N)]])
        ev = np.linalg.eigvals(fullJ)
        kappa = np.linalg.eigvalsh(s*np.outer(e, e)-D*L)[-1]
        series = s-A[core].sum()*D+coefficient*D*D
        rows.append({'DN':D, 'full_fold':float(theta), 'closure_fold':float(kappa),
                     'series_fold':float(series), 'fold_residual':float(residual),
                     'full_jacobian_zero_eigenvalue':float(np.min(np.abs(ev))),
                     'quadratic_error_coefficient':float((kappa-theta)/(D*D)) if D else None,
                     'cubic_series_remainder':float((theta-series)/(D**3)) if D else None,
                     'min_resource':float(R.min()), 'min_population':float(N.min())})
        previous = answer.x
    return {'network':name, 'core_one_based':core+1, 'degree':int(A[core].sum()),
            'zero_fold':float(s), 'loading_B':float(background_loading),
            'predicted_closure_error_coefficient':float(correction),
            'predicted_full_quadratic_coefficient':float(coefficient), 'rows':rows}


if __name__ == '__main__':
    with np.load(HERE.parent/'rgg_paths/RGG_PATH_STATES.npz') as z:
        rgg = z['adjacency'].copy()
    star = np.zeros((5, 5))
    star[0, 1:] = star[1:, 0] = 1
    result = {'scope':'Full steady-state fold expansion; algebraic checks only.',
              'cases':[check(star, 0, 'Star5 hub'), check(rgg, 33, 'RGG36 patch34')]}
    (HERE/'FULL_FOLD_EXPANSION_CHECK.json').write_text(json.dumps(result, indent=2))
    for c in result['cases']:
        print(json.dumps({k:c[k] for k in ['network','degree','zero_fold','predicted_closure_error_coefficient']}
                         | {'measured_error_coefficients':[r['quadratic_error_coefficient'] for r in c['rows'][1:]],
                            'maximum_residual':max(r['fold_residual'] for r in c['rows'])}))
