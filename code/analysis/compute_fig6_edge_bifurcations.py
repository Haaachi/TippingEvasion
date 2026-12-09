"""Compute full-system bifurcation diagrams at edge dispersal rates for all four Figure 6 networks.

Networks (matching Main Text Fig. 6 bottom row):
  a. Path, M=16     at D_N = 0.37  (D_P < D_N < D_T = 0.4906; pattern formation without tipping evasion)
  b. Cycle, M=16    at D_N = 0.37  (D_P < D_N < D_T = 0.4646; pattern formation without tipping evasion)
  c. Star, M=9      at D_N = 0.35  (D_T = 0.3333 < D_N < D_P; collapse despite detached stable patterns)
  d. Complete, M=16 at D_N = 0.10  (D_T = 0.0556 < D_N < D_P; collapse despite detached stable isola)

Every equilibrium point is polished to ||F||_inf < 1e-11 and evaluated with the full 2M x 2M Jacobian.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigvals, null_space, solve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import model

RESULTS_PATH = ROOT / "data/derived/figure6_theory/RESULTS.json"
OUT_PATH = ROOT / "data/derived/figure6_theory/FIG6_EDGE_BIFURCATIONS.json"


def F_and_J_red(N: np.ndarray, th: float, DN: float, L: np.ndarray):
    M = len(N)
    B = np.eye(M) + L + np.diag(N * N)
    R = solve(B, np.full(M, 2.0))
    F = R * (N * N) - th * N - DN * (L @ N)
    Binv = np.linalg.inv(B)
    J = np.diag(2.0 * R * N - th) - DN * L - (N * N)[:, None] * (Binv * (2.0 * R * N)[None, :])
    return F, J, -N, R


def full_stability(N: np.ndarray, th: float, DN: float, L: np.ndarray):
    M = len(N)
    R = solve(np.eye(M) + L + np.diag(N * N), np.full(M, 2.0))
    x = np.concatenate([N, R])
    res = float(np.max(np.abs(model.rhs(x, th, DN, L))))
    ev = eigvals(model.jacobian(x, th, DN, L))
    idx = int(np.argmax(ev.real))
    return float(ev[idx].real), float(ev[idx].imag), res, R


def exact_onset_modes(L: np.ndarray, DN: float):
    """Return sorted list of (theta_T, lambda) for all nonzero Laplacian eigenvalues destabilizing before theta_H=1."""
    evals = np.linalg.eigvalsh(L)[1:]
    out = []
    for lam in evals:
        if DN >= 1.0 / (2.0 + lam) - 1e-14:
            continue
        def f(n):
            return 2.0 * n * (1.0 + lam - n * n) / (lam * (1.0 + n * n) * (1.0 + n * n + lam)) - DN
        lo, hi = 1.0, np.sqrt(1.0 + lam)
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        n = 0.5 * (lo + hi)
        th = 2.0 * n / (1.0 + n * n)
        out.append((float(th), float(lam), float(n)))
    out.sort(key=lambda t: t[0])
    return out


def palc_general(
    F_sub,
    to_full,
    z0: np.ndarray,
    th0: float,
    DN: float,
    L: np.ndarray,
    ds: float = 0.015,
    maxsteps: int = 900,
    th_min: float = 0.50,
    th_max: float = 1.70,
    stop_at_uniform: bool = True,
):
    """Pseudo-arclength continuation in exact (or symmetry-reduced) coordinates z with full 2M Jacobian check."""
    k = len(z0)
    z = z0.copy().astype(float)
    th = float(th0)
    for _ in range(50):
        F, J, _ = F_sub(z, th, DN)
        if np.max(np.abs(F)) < 1e-12:
            break
        z = z - solve(J, F)
    F, J, dth = F_sub(z, th, DN)
    assert np.max(np.abs(F)) < 1e-10, f"Initial Newton failed: res={np.max(np.abs(F))}"
    t0 = null_space(np.hstack([J, dth[:, None]]))[:, 0]
    t0 /= np.linalg.norm(t0)

    def make_pt(zv, thv):
        Nf = to_full(zv)
        re, im, res, _ = full_stability(Nf, thv, DN, L)
        return dict(
            theta=float(thv),
            meanN=float(np.mean(Nf)),
            maxN=float(np.max(Nf)),
            minN=float(np.min(Nf)),
            N=Nf.tolist(),
            spec_abs=re,
            lead_imag=im,
            stable=bool(re < -1e-7),
            residual=res,
        )

    def trace(sign: float):
        u0 = np.concatenate([z, [th]])
        u = u0.copy()
        tv = t0 * sign
        cur_ds = ds
        pts = []
        closed = False
        for step in range(maxsteps):
            up = u + cur_ds * tv
            ok = False
            for _ in range(25):
                F, J, dth = F_sub(up[:-1], up[-1], DN)
                g = float(np.dot(up - (u + cur_ds * tv), tv))
                rv = np.concatenate([F, [g]])
                if np.max(np.abs(rv)) < 1e-11:
                    ok = True
                    break
                try:
                    du = solve(np.vstack([np.hstack([J, dth[:, None]]), tv[None, :]]), -rv)
                except Exception:
                    break
                up = up + du
            if not ok or up[-1] < th_min or up[-1] > th_max or np.min(up[:-1]) < -0.02 or np.max(up[:-1]) > 8.0:
                cur_ds *= 0.5
                if cur_ds < 5e-5:
                    break
                continue
            F, J, dth = F_sub(up[:-1], up[-1], DN)
            rhs = np.zeros(k + 1)
            rhs[-1] = 1.0
            try:
                tnew = solve(np.vstack([np.hstack([J, dth[:, None]]), tv[None, :]]), rhs)
                tnew /= np.linalg.norm(tnew)
                if np.dot(tnew, tv) < 0:
                    tnew = -tnew
                tv = tnew
            except Exception:
                break
            u = up
            Nf = to_full(u[:-1])
            pts.append(make_pt(u[:-1], u[-1]))
            if cur_ds < ds:
                cur_ds = min(ds, cur_ds * 1.35)
            if step > 25 and np.linalg.norm(u - u0) < 1.6 * ds:
                closed = True
                break
            if stop_at_uniform and np.ptp(Nf) < 5e-4:
                break
            if np.max(Nf) < 1e-3:
                break
        return pts, closed

    p_pos, closed = trace(+1.0)
    p0 = make_pt(z, th)
    if closed:
        return [p0] + p_pos + [p0], True
    p_neg, _ = trace(-1.0)
    return list(reversed(p_neg)) + [p0] + p_pos, False


def homogeneous_branch(L: np.ndarray, DN: float, th_min: float = 0.70):
    """Exact homogeneous upper and lower branches with full 2M Jacobian stability."""
    M = L.shape[0]
    ths = np.concatenate([
        np.linspace(th_min, 0.99, 120),
        np.linspace(0.99, 0.999, 60),
        np.linspace(0.999, 1.0, 120),
    ])
    ths = np.unique(ths)
    upper, lower = [], []
    for th in ths:
        s = np.sqrt(max(0.0, 1.0 - th * th))
        for arr, nval in [(upper, (1.0 + s) / th), (lower, (1.0 - s) / th)]:
            N = np.full(M, nval)
            re, im, res, _ = full_stability(N, th, DN, L)
            arr.append(dict(
                theta=float(th),
                meanN=float(nval),
                maxN=float(nval),
                minN=float(nval),
                spec_abs=re,
                stable=bool(re < -1e-9),
            ))
    return upper, lower


def continue_seed_in_DN(F_sub, z_init, th_ref, DN_start, DN_target, n_hom=20, L_relax=None):
    z = z_init.copy().astype(float)
    if L_relax is not None:
        M = len(z)
        R0 = solve(np.eye(M) + L_relax + np.diag(z * z), np.full(M, 2.0))
        sol = solve_ivp(lambda t, y: model.rhs(y, th_ref, DN_start, L_relax), (0.0, 200.0), np.concatenate([z, R0]), method="BDF", rtol=1e-8, atol=1e-10)
        z = sol.y[:M, -1]
    for d in np.linspace(DN_start, DN_target, n_hom):
        for _ in range(40):
            F, J, _ = F_sub(z, th_ref, d)
            if np.max(np.abs(F)) < 1e-12:
                break
            z = z - 0.7 * solve(J, F)
    return z


def forward_collapse_check(L: np.ndarray, DN: float, th_start: float, th_end: float, step: float, eps: float = 1e-4, seed: int = 17):
    """Quasistatic forward ODE verification along homogeneous upper branch to confirm exact collapse behavior."""
    M = L.shape[0]
    rng = np.random.default_rng(seed)
    n0 = (1.0 + np.sqrt(1.0 - th_start ** 2)) / th_start
    N = np.full(M, n0)
    R = solve(np.eye(M) + L + np.diag(N * N), np.full(M, 2.0))
    traj = []
    th = th_start
    max_transient_ptp = 0.0
    transient_snap = None
    while th <= th_end + 1e-12:
        pN = rng.uniform(-1.0, 1.0, M)
        pN -= pN.mean()
        pR = rng.uniform(-1.0, 1.0, M)
        pR -= pR.mean()
        y0 = np.concatenate([N * (1.0 + eps * pN), R * (1.0 + eps * pR)])
        sol = solve_ivp(lambda t, y: model.rhs(y, th, DN, L), (0.0, 2000.0), y0, method="BDF", rtol=1e-9, atol=1e-11)
        # check transient max pattern contrast during relaxation
        ptps = np.ptp(sol.y[:M, :], axis=0)
        i_pk = int(np.argmax(ptps))
        if float(ptps[i_pk]) > max_transient_ptp:
            max_transient_ptp = float(ptps[i_pk])
            transient_snap = dict(
                theta=float(th),
                t=float(sol.t[i_pk]),
                ptp=float(ptps[i_pk]),
                N=sol.y[:M, i_pk].tolist(),
            )
        N, R = sol.y[:M, -1], sol.y[M:, -1]
        alive = bool(np.max(N) > 1e-5)
        traj.append(dict(theta=float(th), meanN=float(np.mean(N)), maxN=float(np.max(N)), ptp=float(np.ptp(N)), alive=alive))
        if not alive:
            break
        th = round(th + step, 6)
    return dict(steps=traj, max_transient_ptp=max_transient_ptp, transient_snap=transient_snap)


def forward_time_trace(L: np.ndarray, DN: float, th: float, eps: float = 1e-3, seed: int = 7, tmax: float = 5000.0):
    """High-resolution M-patch ODE trace right past destabilization (theta_T < theta < 1 or theta > 1)."""
    M = L.shape[0]
    rng = np.random.default_rng(seed)
    Nu = (1.0 + np.sqrt(max(1.0 - th ** 2, 0.0))) / min(th, 1.0)
    p = rng.standard_normal(M)
    p -= p.mean()
    N0 = np.maximum(Nu * (1.0 + eps * p), 0.0)
    R0 = solve(np.eye(M) + L + np.diag(N0 * N0), np.full(M, 2.0))
    y0 = np.concatenate([N0, R0])

    def ev_extinct(t, y):
        return float(np.mean(np.maximum(y[:M], 0.0)) - 1e-4)
    ev_extinct.terminal = False

    sol = solve_ivp(lambda t, y: model.rhs(y, th, DN, L), (0.0, tmax), y0, method="BDF",
                    rtol=1e-9, atol=1e-11, max_step=1.0, dense_output=True)
    t_raw = sol.t
    N_raw = np.maximum(sol.y[:M, :], 0.0)
    ptp_raw = np.ptp(N_raw, axis=0)
    mean_raw = N_raw.mean(axis=0)
    i_pk = int(np.argmax(ptp_raw))
    t_pk = float(t_raw[i_pk])
    icoll = np.where(mean_raw < 1e-3)[0]
    t_coll = float(t_raw[icoll[0]]) if len(icoll) else float(t_raw[-1])

    if th < 1.0:
        t0 = max(0.0, t_pk - 95.0)
        t1 = min(float(t_raw[-1]), t_coll + 22.0)
    else:
        t0 = 0.0
        t1 = min(float(t_raw[-1]), t_coll + 15.0)

    t_grid = np.linspace(t0, t1, 240)
    N_grid = np.maximum(sol.sol(t_grid)[:M, :], 0.0)
    ptp_grid = np.ptp(N_grid, axis=0)
    mean_grid = N_grid.mean(axis=0)
    i_pk_g = int(np.argmax(ptp_grid))
    i_mid = int(np.argmin(np.abs(mean_grid - 0.55)))

    return dict(
        theta=float(th),
        eps=float(eps),
        seed=int(seed),
        t0=float(t0),
        t_rel=(t_grid - t0).tolist(),
        t_peak_rel=float(t_grid[i_pk_g] - t0),
        t_coll_rel=float(t_coll - t0),
        max_ptp=float(ptp_grid[i_pk_g]),
        max_N=float(N_grid[:, i_pk_g].max()),
        min_N_at_peak=float(N_grid[:, i_pk_g].min()),
        N_at_peak=N_grid[:, i_pk_g].tolist(),
        t_mid_rel=float(t_grid[i_mid] - t0),
        N_at_mid=N_grid[:, i_mid].tolist(),
        meanN=mean_grid.tolist(),
        ptp=ptp_grid.tolist(),
        N_series=N_grid.tolist(),
    )


def summarize(label: str, pts: list[dict], closed: bool):
    ths = np.array([p["theta"] for p in pts])
    st = np.array([p["stable"] for p in pts])
    mres = max(p["residual"] for p in pts)
    th_fold = float(ths.max())
    th_st = (float(ths[st].min()), float(ths[st].max())) if st.any() else (np.nan, np.nan)
    print(f"  {label:20s} | n={len(pts):4d} closed={str(closed):5s} | th=[{ths.min():.5f}, {th_fold:.5f}] | stable=[{th_st[0]:.5f}, {th_st[1]:.5f}] (n_st={st.sum():3d}) | max_res={mres:.1e}")


def main():
    res = json.load(open(RESULTS_PATH))
    byid = {g["id"]: g for g in res["graphs"]}
    out = dict(
        description="Full-system bifurcation diagrams at edge dispersal rates for the four Figure 6 examples.",
        graphs={},
    )

    # =========================================================================
    # 1. Path, 16 at D_N = 0.37 (D_P < D_N < D_T = 0.4906)
    # =========================================================================
    print("=== 1. PATH 16 (D_N = 0.37) ===")
    g = byid["path16"]
    A = np.array(g["adjacency"], float)
    L = model.laplacian(A)
    DN = 0.37
    onsets = exact_onset_modes(L, DN)
    print(f"  Onset modes ({len(onsets)}): first={onsets[0]}, second={onsets[1] if len(onsets)>1 else None}")

    def F_full_path(z, th, d):
        F, J, dth, _ = F_and_J_red(z, th, d, L)
        return F, J, dth

    branches_path = {}
    # (a) Boundary end-peak (node 1) — trace full snaking ladder up to onset and down to end peak
    N_end = np.full(16, 0.02); N_end[0] = 2.0; N_end[1] = 1.0
    N_end = continue_seed_in_DN(F_full_path, N_end, 0.98, 0.30, DN, n_hom=25, L_relax=L)
    pts, cl = palc_general(F_full_path, lambda z: z, N_end, 0.98, DN, L, ds=0.015, maxsteps=1600, th_min=0.90, th_max=1.05)
    summarize("end-peak", pts, cl)
    branches_path["end_peak"] = dict(label="End-anchored front / peak", closed=cl, points=pts)

    # (b) Interior mid-peak (nodes 8-9)
    N_mid = np.array([0.01]*5 + [0.1, 0.4, 1.1, 1.4, 1.1, 0.4, 0.1] + [0.01]*4)
    N_mid = continue_seed_in_DN(F_full_path, N_mid, 0.98, 0.35, DN, n_hom=15, L_relax=L)
    pts, cl = palc_general(F_full_path, lambda z: z, N_mid, 0.98, DN, L, ds=0.015, maxsteps=700, th_min=0.90, th_max=1.05)
    summarize("mid-peak", pts, cl)
    branches_path["mid_peak"] = dict(label="Interior peak", closed=cl, points=pts)

    # (c) Two-interior peaks (symmetric)
    N_two = np.array([0.05, 0.3, 1.1, 1.4, 1.0, 0.3, 0.05, 0.02, 0.02, 0.05, 0.3, 1.0, 1.4, 1.1, 0.3, 0.05])
    N_two = continue_seed_in_DN(F_full_path, N_two, 0.985, 0.35, DN, n_hom=15, L_relax=L)
    pts, cl = palc_general(F_full_path, lambda z: z, N_two, 0.985, DN, L, ds=0.015, maxsteps=700, th_min=0.90, th_max=1.05)
    summarize("two-peak", pts, cl)
    branches_path["two_peak"] = dict(label="Two peaks", closed=cl, points=pts)

    hom_u, hom_l = homogeneous_branch(L, DN, th_min=0.94)
    fwd = forward_collapse_check(L, DN, th_start=0.996, th_end=1.001, step=0.0002, eps=1e-4, seed=11)
    print(f"  Forward collapse: last_alive={next((s['theta'] for s in reversed(fwd['steps']) if s['alive']), None)}, collapse_at={fwd['steps'][-1]['theta']:.5f}, max_transient_ptp={fwd['max_transient_ptp']:.4f}")
    out["graphs"]["path16"] = dict(
        title="Path ($M=16$)", side="left", DN=DN, DT=g["DT"], DP_hat=g["DP_hat"],
        adjacency=g["adjacency"], coordinates=g["coordinates"],
        onsets=onsets[:4], homogeneous_upper=hom_u, homogeneous_lower=hom_l,
        branches=branches_path, forward=fwd,
        forward_trace=forward_time_trace(L, DN, 0.99985, eps=1e-3, seed=7, tmax=4000.0),
    )

    # =========================================================================
    # 2. Cycle, 16 at D_N = 0.37 (D_P < D_N < D_T = 0.4646)
    # =========================================================================
    print("\n=== 2. CYCLE 16 (D_N = 0.37) ===")
    g = byid["cycle16"]
    A = np.array(g["adjacency"], float)
    L = model.laplacian(A)
    DN = 0.37
    onsets = exact_onset_modes(L, DN)
    print(f"  Onset modes ({len(onsets)}): first={onsets[0]}, third={onsets[2] if len(onsets)>2 else None}")

    def F_full_cyc(z, th, d):
        F, J, dth, _ = F_and_J_red(z, th, d, L)
        return F, J, dth

    branches_cyc = {}
    # (a) 1-peak cluster — trace full snaking ladder up to onset and down to 1-peak fold
    N_c1 = np.array([1.4, 1.1, 0.4, 0.1] + [0.01]*9 + [0.1, 0.4, 1.1])
    N_c1 = continue_seed_in_DN(F_full_cyc, N_c1, 0.98, 0.35, DN, n_hom=15, L_relax=L)
    pts, cl = palc_general(F_full_cyc, lambda z: z, N_c1, 0.98, DN, L, ds=0.015, maxsteps=1600, th_min=0.90, th_max=1.05)
    summarize("1-peak", pts, cl)
    branches_cyc["one_peak"] = dict(label="Localized 1-arc / peak", closed=cl, points=pts)

    # (b) 2-peak cluster
    N_c2 = np.array([1.4, 1.0, 0.3, 0.05, 0.02, 0.05, 0.3, 1.0]*2)
    N_c2 = continue_seed_in_DN(F_full_cyc, N_c2, 0.985, 0.35, DN, n_hom=15, L_relax=L)
    pts, cl = palc_general(F_full_cyc, lambda z: z, N_c2, 0.985, DN, L, ds=0.015, maxsteps=700, th_min=0.90, th_max=1.05)
    summarize("2-peak", pts, cl)
    branches_cyc["two_peak"] = dict(label="Two peaks", closed=cl, points=pts)

    hom_u, hom_l = homogeneous_branch(L, DN, th_min=0.94)
    fwd = forward_collapse_check(L, DN, th_start=0.996, th_end=1.001, step=0.0002, eps=1e-4, seed=11)
    print(f"  Forward collapse: last_alive={next((s['theta'] for s in reversed(fwd['steps']) if s['alive']), None)}, collapse_at={fwd['steps'][-1]['theta']:.5f}, max_transient_ptp={fwd['max_transient_ptp']:.4f}")
    out["graphs"]["cycle16"] = dict(
        title="Cycle ($M=16$)", side="left", DN=DN, DT=g["DT"], DP_hat=g["DP_hat"],
        adjacency=g["adjacency"], coordinates=g["coordinates"],
        onsets=onsets[:4], homogeneous_upper=hom_u, homogeneous_lower=hom_l,
        branches=branches_cyc, forward=fwd,
        forward_trace=forward_time_trace(L, DN, 0.99993, eps=1e-3, seed=7, tmax=4000.0),
    )

    # =========================================================================
    # 3. Star, 9 (k=8) at D_N = 0.35 (D_T = 1/3 < D_N < D_P)
    # =========================================================================
    print("\n=== 3. STAR 9 (D_N = 0.35) ===")
    g = byid["star9"]
    A = np.array(g["adjacency"], float)
    L = model.laplacian(A)
    DN = 0.35
    onsets = exact_onset_modes(L, DN)
    print(f"  Onset modes ({len(onsets)}): {onsets}")

    branches_star = {}
    for m, label in [(1, "1 leaf"), (2, "2 leaves"), (3, "3 leaves")]:
        # Exact 3-group symmetry reduction: z = [N_hub, N_high_leaf (m), N_low_leaf (8-m)]
        def to_full_star(z, m=m):
            N = np.full(9, z[2])
            N[0] = z[0]
            N[1:1 + m] = z[1]
            return N

        def F_sub_star(z, th, d, m=m):
            Ls = np.array([
                [8.0, -float(m), -float(8 - m)],
                [-1.0, 1.0, 0.0],
                [-1.0, 0.0, 1.0],
            ], float)
            B = np.eye(3) + Ls + np.diag(z * z)
            R = solve(B, np.full(3, 2.0))
            F = R * (z * z) - th * z - d * (Ls @ z)
            Binv = np.linalg.inv(B)
            J = np.diag(2.0 * R * z - th) - d * Ls - (z * z)[:, None] * (Binv * (2.0 * R * z)[None, :])
            return F, J, -z

        z0 = np.array([0.22, 1.60, 0.06])
        if m == 1:
            w = g["stable_witness"]
            z0 = np.array([w["N"][0], w["N"][1], w["N"][2]])
            z0 = continue_seed_in_DN(F_sub_star, z0, 1.00, w["DN"], DN, n_hom=15)
            th_seed = 1.00
        else:
            th_seed = 0.99
            for _ in range(40):
                F, J, _ = F_sub_star(z0, th_seed, DN)
                if np.max(np.abs(F)) < 1e-12:
                    break
                z0 = z0 - 0.7 * solve(J, F)
        pts, cl = palc_general(F_sub_star, to_full_star, z0, th_seed, DN, L, ds=0.015, maxsteps=800, th_min=0.75, th_max=1.10)
        summarize(f"star9_{m}leaf", pts, cl)
        branches_star[f"leaf_{m}"] = dict(label=label, closed=cl, points=pts)

    hom_u, hom_l = homogeneous_branch(L, DN, th_min=0.78)
    fwd = forward_collapse_check(L, DN, th_start=0.98, th_end=1.01, step=0.002, eps=1e-4, seed=11)
    print(f"  Forward collapse: last_alive={next((s['theta'] for s in reversed(fwd['steps']) if s['alive']), None)}, collapse_at={fwd['steps'][-1]['theta']:.5f}")
    out["graphs"]["star9"] = dict(
        title="Star ($M=9$)", side="right", DN=DN, DT=g["DT"], DP_hat=g["DP_hat"],
        adjacency=g["adjacency"], coordinates=g["coordinates"],
        onsets=onsets, homogeneous_upper=hom_u, homogeneous_lower=hom_l,
        branches=branches_star, forward=fwd,
        forward_trace=forward_time_trace(L, DN, 1.001, eps=1e-3, seed=7, tmax=200.0),
    )

    # =========================================================================
    # 4. Complete, 16 (K16) at D_N = 0.10 (D_T = 0.0556 < D_N < D_P)
    # =========================================================================
    print("\n=== 4. COMPLETE 16 (D_N = 0.10) ===")
    g = byid["complete16"]
    A = np.array(g["adjacency"], float)
    L = model.laplacian(A)
    DN = 0.10
    onsets = exact_onset_modes(L, DN)
    print(f"  Onset modes ({len(onsets)}): {onsets}")

    def to_full_k1(z):
        N = np.full(16, z[1])
        N[0] = z[0]
        return N

    def F_sub_k1(z, th, d):
        Ls = np.array([[15.0, -15.0], [-1.0, 1.0]], float)
        B = np.eye(2) + Ls + np.diag(z * z)
        R = solve(B, np.full(2, 2.0))
        F = R * (z * z) - th * z - d * (Ls @ z)
        Binv = np.linalg.inv(B)
        J = np.diag(2.0 * R * z - th) - d * Ls - (z * z)[:, None] * (Binv * (2.0 * R * z)[None, :])
        return F, J, -z

    w = g["stable_witness"]
    z0 = np.array([w["N"][0], w["N"][1]])
    z0 = continue_seed_in_DN(F_sub_k1, z0, w["theta"], w["DN"], DN, n_hom=10)
    pts, cl = palc_general(F_sub_k1, to_full_k1, z0, w["theta"], DN, L, ds=0.015, maxsteps=800, th_min=0.70, th_max=1.60)
    summarize("K16_1_15_isola", pts, cl)

    hom_u, hom_l = homogeneous_branch(L, DN, th_min=0.78)
    fwd = forward_collapse_check(L, DN, th_start=0.98, th_end=1.01, step=0.002, eps=1e-4, seed=11)
    print(f"  Forward collapse: last_alive={next((s['theta'] for s in reversed(fwd['steps']) if s['alive']), None)}, collapse_at={fwd['steps'][-1]['theta']:.5f}")
    out["graphs"]["complete16"] = dict(
        title="Complete ($M=16$)", side="right", DN=DN, DT=g["DT"], DP_hat=g["DP_hat"],
        adjacency=g["adjacency"], coordinates=g["coordinates"],
        onsets=onsets, homogeneous_upper=hom_u, homogeneous_lower=hom_l,
        branches={"single_peak": dict(label="1-peak isola", closed=cl, points=pts)},
        forward=fwd,
        forward_trace=forward_time_trace(L, DN, 1.001, eps=1e-3, seed=7, tmax=200.0),
    )

    OUT_PATH.write_text(json.dumps(out, indent=1))
    print(f"\nSaved verified bifurcation data to {OUT_PATH} ({OUT_PATH.stat().st_size/1024:.1f} KB)")


def update_traces_only():
    out = json.load(open(OUT_PATH))
    cfg = {
        "path16": (0.99985, 4000.0),
        "cycle16": (0.99993, 4000.0),
        "star9": (1.001, 200.0),
        "complete16": (1.001, 200.0),
    }
    for key, (th, tmax) in cfg.items():
        g = out["graphs"][key]
        L = model.laplacian(np.array(g["adjacency"], float))
        tr = forward_time_trace(L, g["DN"], th, eps=1e-3, seed=7, tmax=tmax)
        g["forward_trace"] = tr
        print(f"  {key:10s} DN={g['DN']:.2f} th={th}: max_ptp={tr['max_ptp']:.4f}, max_N={tr['max_N']:.3f}, t_peak={tr['t_peak_rel']:.1f}, t_coll={tr['t_coll_rel']:.1f}")
    OUT_PATH.write_text(json.dumps(out, indent=1))
    print(f"Updated traces in {OUT_PATH} ({OUT_PATH.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    if "--traces-only" in sys.argv:
        update_traces_only()
    else:
        main()
