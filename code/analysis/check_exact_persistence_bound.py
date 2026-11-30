"""Check an exact steady-state identity on the existing RGG endpoints.

The proof is algebraic. This script checks signs, normalizations and the
spectral consequence against saved equilibria; it launches no trajectories.
"""
from pathlib import Path
import csv
import json
import numpy as np


HERE=Path(__file__).resolve().parents[2]/'data/derived/manuscript_theory'


def thresholds(A):
    L = np.diag(A.sum(1)) - A
    lam = np.linalg.eigvalsh(L)
    return dict(lambda2=float(lam[1]), Turing_cutoff=float(1/(2+lam[1])),
                exact_nonexistence_bound=float(1/(1+np.sqrt(1+lam[1]))))


def main():
    metrics = {r['id']: r for r in csv.DictReader((HERE.parent/'rgg_paths/RGG_PATH_METRICS.csv').open())}
    with np.load(HERE.parent/'rgg_paths/RGG_PATH_STATES.npz') as data:
        A = data['adjacency'].copy()
        states = data['terminal'].copy()
        ids = data['ids'].copy()
    M = len(A)
    L = np.diag(A.sum(1)) - A
    I = np.eye(M)
    G = np.linalg.inv(I+L)
    lam, V = np.linalg.eigh(L)
    rows = []
    for ident, state in zip(ids, states):
        r = metrics[ident]
        theta, D = float(r['theta_end']), float(r['DN'])
        N, R = state[:M], state[M:]
        q = R*N*N
        H = np.linalg.inv(theta*I+D*L)
        lhs = q@(H@H-G)@q
        rhs = np.sum(N*N*(R-1)**2)
        components = V.T@q
        weights = 1/(theta+D*lam)**2 - 1/(1+lam)
        spectral = np.sum(components**2*weights)
        scale = max(1., abs(lhs), abs(rhs))
        upper = float(max(np.sqrt(1+lam[1:])-D*lam[1:]))
        cv2 = float(np.var(q)/np.mean(q)**2)
        required_cv2 = None
        if theta > 1:
            assert theta < upper, (str(ident), theta, upper)
            wmax = float(max(weights[1:]))
            assert wmax > 0
            required_cv2 = float((1-theta**-2)/wmax)
            assert cv2 >= required_cv2-1e-7
        assert cv2 <= M-1+1e-7
        rows.append(dict(id=str(ident), DN=D, theta=theta,
                         identity_relative_error=float(abs(lhs-rhs)/scale),
                         spectral_identity_error=float(abs(spectral-lhs)/scale),
                         spectral_postfold_ceiling=upper,
                         production_cv_squared=cv2,
                         required_production_cv_squared=required_cv2))
    star = np.zeros((5, 5))
    star[0, 1:] = star[1:, 0] = 1
    star_L = np.diag(star.sum(1))-star
    star_G = np.linalg.inv(np.eye(5)+star_L)
    star_theta = float(star_G[0, 0]**-.5)
    star_q = np.array([star_theta**2, 0, 0, 0, 0])
    star_cv2 = float(np.var(star_q)/np.mean(star_q)**2)
    star_weights = star_theta**-2-1/(1+np.linalg.eigvalsh(star_L)[1:])
    star_lower = float((1-star_theta**-2)/max(star_weights))
    assert abs(star_cv2-star_lower)<1e-12 and abs(star_cv2-4)<1e-12
    result = dict(
        identity='q^T(H^2-G)q = sum_i N_i^2(R_i-1)^2, q=R*N^2',
        scope='Complete quadratic reaction model, DR=1; all nonzero equilibria, irrespective of stability.',
        necessary_postfold_condition='theta < max_{alpha>=2}[sqrt(1+lambda_alpha)-DN*lambda_alpha] for theta>1',
        cutoff_bound='DP <= DB = 1/(1+sqrt(1+lambda2)) < 1/2',
        proof='If all modal weights of H^2-G are nonpositive, its quadratic form is negative for a nonzero nonnegative production vector at theta>1, because the uniform component has strictly negative weight. This contradicts the nonnegative squared norm.',
        saved_endpoints_checked=len(rows),
        max_identity_relative_error=max(r['identity_relative_error'] for r in rows),
        max_spectral_identity_error=max(r['spectral_identity_error'] for r in rows),
        postfold_production_contrast=dict(
            condition='CV(q)^2 >= (1-theta^(-2))/max_{alpha>=2}[(theta+DN*lambda_alpha)^(-2)-(1+lambda_alpha)^(-1)]',
            nonnegative_production_bound='CV(q)^2 <= M-1',
            checked=sum(r['theta']>1 for r in rows),
            minimum_margin=min(r['production_cv_squared']-r['required_production_cv_squared']
                               for r in rows if r['theta']>1),
            sharp_zero_dispersal_star=dict(nodes=5,theta=star_theta,
                measured_cv_squared=star_cv2,lower_bound=star_lower,upper_bound=4)),
        graphs={'RGG36':thresholds(A), 'Star5':thresholds(star)},
        rows=rows)
    (HERE/'EXACT_PERSISTENCE_BOUND.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}, indent=2))


if __name__ == '__main__':
    main()
