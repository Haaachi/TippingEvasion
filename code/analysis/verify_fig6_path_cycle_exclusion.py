"""Multi-start Newton equilibrium audit for P_16 and C_16 across D_N < D_T.

Tests whether any nontrivial postfold equilibrium (theta > 1, stable or unstable)
is found by structured + random multi-start Newton root-finding on the 16-patch
path (D_T = 0.490574) and 16-patch cycle (D_T = 0.464632) at theta = 1.0005.
Also records exact spectral bounds (D_T, D_B) and subcriticality (lambda_2 < 2).
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import root

ROOT = Path(__file__).resolve().parents[2]


def cycle_L(M):
    A = np.zeros((M, M), dtype=float)
    for i in range(M):
        A[i, (i + 1) % M] = 1.0
        A[i, (i - 1) % M] = 1.0
    return np.diag(A.sum(axis=1)) - A


def path_L(M):
    A = np.zeros((M, M), dtype=float)
    for i in range(M - 1):
        A[i, i + 1] = 1.0
        A[i + 1, i] = 1.0
    return np.diag(A.sum(axis=1)) - A


def build_seeds(M, n_total=500, seed=20261209):
    rng = np.random.default_rng(seed)
    seeds = []
    # 1. Single-patch peaks (16)
    for i in range(M):
        v = np.full(M, 0.1)
        v[i] = 2.0
        seeds.append(v)
    # 2. Contiguous clusters of width k = 2..8 (7 * 16 = 112)
    for w in range(2, 9):
        for i in range(M):
            v = np.full(M, 0.1)
            for j in range(w):
                v[(i + j) % M] = 1.5
            seeds.append(v)
    # 3. Periodic / multi-peak waves (k_peaks = 2, 3, 4, 8; 4 * 8 = 32)
    idx = np.arange(M)
    for kp in (2, 3, 4, 8):
        for phase in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            seeds.append(0.8 + 0.75 * np.cos(kp * 2 * np.pi * idx / M + phase))
    # 4. Perturbed uniform near fold (40)
    for _ in range(40):
        seeds.append(np.clip(1.0 + rng.normal(0.0, 0.35, M), 0.01, 3.0))
    # 5. Broad random draws covering [0, 2.5]^M and sparse high-contrast draws
    while len(seeds) < n_total:
        if len(seeds) % 2 == 0:
            seeds.append(rng.uniform(0.0, 2.5, M))
        else:
            mask = rng.random(M) < rng.uniform(0.1, 0.6)
            v = np.where(mask, rng.uniform(0.8, 2.8, M), rng.uniform(0.0, 0.25, M))
            seeds.append(v)
    return seeds[:n_total]


def full_jacobian_abscissa(L, N, R, theta, DN):
    M = L.shape[0]
    J_NN = np.diag(2.0 * R * N - theta) - DN * L
    J_NR = np.diag(N * N)
    J_RN = np.diag(-2.0 * R * N)
    J_RR = np.diag(-1.0 - N * N) - L
    J = np.block([[J_NN, J_NR], [J_RN, J_RR]])
    return float(np.max(np.real(np.linalg.eigvals(J))))


def audit_graph(name, L, DNs, theta=1.0005, n_seeds=500):
    M = L.shape[0]
    evals = np.linalg.eigvalsh(L)
    lam2 = float(evals[1])
    DT = 1.0 / (2.0 + lam2)
    DB = 1.0 / (1.0 + np.sqrt(1.0 + lam2))
    seeds = build_seeds(M, n_total=n_seeds)
    eye = np.eye(M)
    two = np.full(M, 2.0)

    results = []
    for DN in DNs:
        n_nontrivial = 0
        n_stable = 0
        max_N_found = None
        for N0 in seeds:
            def F(N):
                R = np.linalg.solve(eye + L + np.diag(N * N), two)
                return R * N * N - theta * N - DN * (L @ N)

            sol = root(F, N0, method='hybr', tol=1e-12)
            if not sol.success:
                continue
            N = sol.x
            if np.min(N) < -1e-6 or np.max(N) < 1e-3 or np.std(N) < 1e-3:
                continue
            res = float(np.max(np.abs(F(N))))
            if res < 1e-9:
                n_nontrivial += 1
                R = np.linalg.solve(eye + L + np.diag(N * N), two)
                absc = full_jacobian_abscissa(L, N, R, theta, DN)
                if absc < -1e-7:
                    n_stable += 1
                mn = float(np.max(N))
                if max_N_found is None or mn > max_N_found:
                    max_N_found = mn
        row = {
            'DN': float(DN),
            'below_DT': bool(DN < DT),
            'n_seeds': n_seeds,
            'n_nontrivial_equilibria': n_nontrivial,
            'n_stable_equilibria': n_stable,
            'max_N': max_N_found,
        }
        results.append(row)
        print(f"  {name} DN={DN:.4f}: nontrivial={n_nontrivial}/{n_seeds}, stable={n_stable}/{n_seeds}")

    return {
        'name': name,
        'M': M,
        'lambda2': lam2,
        'DT': DT,
        'DB': DB,
        'theta_test': theta,
        'sweeps': results,
    }


def main():
    DNs = [0.355, 0.365, 0.370, 0.400, 0.450]
    out = {
        'description': 'Multi-start Newton audit for nontrivial postfold equilibria (theta=1.0005) on P_16 and C_16.',
        'graphs': [
            audit_graph('Path_16', path_L(16), DNs, theta=1.0005, n_seeds=500),
            audit_graph('Cycle_16', cycle_L(16), DNs, theta=1.0005, n_seeds=500),
        ],
    }
    out_path = ROOT / 'data/derived/manuscript_theory/FIG6_PATH_CYCLE_EXCLUSION_AUDIT.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f'Saved audit to {out_path}')


if __name__ == '__main__':
    main()
