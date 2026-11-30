"""Minimal runnable demonstration of TippingEvasion core physics on the 5-patch star:
1. Homogeneous Turing onset threshold (Eq. 4 / Methods Eq. 9)
2. Single-source last surviving capacity prediction (Eq. 6)
3. Quasistatic forward BDF integration across D_N = 0.130 vs 0.131 bracketing D_A ~ 0.1308

Run: python3 code/simulation/quickstart_demo.py
"""

import sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from model import laplacian, rhs, jacobian  # noqa: E402


def single_source_capacity(L, DN, patch_idx):
    """Solve Eq. (6): kappa_c = s_c * kappa_c * [(kappa_c I + DN L)^{-1}]_{cc}."""
    M = L.shape[0]
    G = np.linalg.inv(np.eye(M) + L)
    s_c = 1.0 / np.sqrt(G[patch_idx, patch_idx])
    if DN == 0.0:
        return s_c

    def residual(kappa):
        H_cc = np.linalg.inv(kappa * np.eye(M) + DN * L)[patch_idx, patch_idx]
        return kappa - s_c * kappa * H_cc

    return brentq(residual, 1.0 - 1e-6, s_c + 1e-6)


def quasistatic_star_run(DN, theta_start=0.95, theta_end=1.30, step=0.002, eps=1e-4, seed=42):
    """Step mortality theta upward with small zero-sum perturbations and relax with BDF."""
    A = np.zeros((5, 5), dtype=float)
    A[0, 1:] = 1.0
    A[1:, 0] = 1.0
    L = laplacian(A)
    rng = np.random.default_rng(seed)

    # Start on upper homogeneous equilibrium (theta = N * R, R = 2 / (1 + N^2))
    n0 = (1.0 + np.sqrt(max(0.0, 1.0 - theta_start**2))) / theta_start
    y = np.r_[np.full(5, n0), np.full(5, 2.0 / (1.0 + n0**2))]

    last_living_theta = theta_start
    last_living_N = y[:5].copy()
    thetas = np.arange(theta_start, theta_end + 0.5 * step, step)
    for theta in thetas:
        xi = rng.uniform(-1.0, 1.0, size=5)
        xi -= np.dot(y[:5], xi) / max(np.sum(y[:5]), 1e-12)
        xi /= max(1.0, np.max(np.abs(xi)))
        y_pert = y.copy()
        y_pert[:5] = np.maximum(1e-12, y[:5] * (1.0 + eps * xi))

        sol = solve_ivp(
            lambda _t, state: rhs(state, float(theta), DN, L),
            (0.0, 4000.0),
            y_pert,
            method="BDF",
            jac=lambda _t, state: jacobian(state, float(theta), DN, L),
            rtol=1e-8,
            atol=1e-10,
        )
        y = sol.y[:, -1]
        if np.max(y[:5]) < 1e-4:
            break
        last_living_theta = float(theta)
        last_living_N = y[:5].copy()
    return last_living_theta, last_living_N


def main():
    A = np.zeros((5, 5), dtype=float)
    A[0, 1:] = 1.0
    A[1:, 0] = 1.0
    L = laplacian(A)

    print("=== 5-Patch Star Demonstration ===")
    print(f"Predicted Eq. (6) fold capacities at DN=0.130: hub={single_source_capacity(L, 0.130, 0):.4f}, leaf={single_source_capacity(L, 0.130, 1):.4f}")
    print(f"Predicted Eq. (6) fold capacities at DN=0.131: hub={single_source_capacity(L, 0.131, 0):.4f}, leaf={single_source_capacity(L, 0.131, 1):.4f}")

    for DN in (0.130, 0.131):
        theta_end, N_end = quasistatic_star_run(DN)
        winner = "hub" if np.argmax(N_end) == 0 else f"leaf({np.argmax(N_end)})"
        print(f"DN={DN:.3f}: last living theta={theta_end:.4f}, survivor={winner}, N={np.round(N_end, 4)}")


if __name__ == "__main__":
    main()
