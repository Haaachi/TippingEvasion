"""Compute exact star Morse orientation-reversal decomposition, fixed-D_N branch
sections (k=4 and k=15), fold-cusp geometry, and degree-scaling curves (k=3..100).

Outputs:
  data/derived/manuscript_theory/STAR_ORIENTATION_REVERSAL.json

All reduced-system equilibria are certified against the full (k+1)-patch Jacobian
(both synchronized-manifold and transverse leaf-difference blocks).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, root

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "data/derived/manuscript_theory/STAR_ORIENTATION_REVERSAL.json"
ORG_REF = ROOT / "data/derived/manuscript_theory/ORGANIZER_HIGH_PRECISION.json"


# ---------------------------------------------------------------------------
# 1. Exact 6-variable synchronized (k-1)-high-leaf star equations
#    State ordering: x = (N_h, N_H, N_L, R_h, R_H, R_L)
# ---------------------------------------------------------------------------
def L_red(k: float) -> np.ndarray:
    return np.array(
        [[k, -(k - 1.0), -1.0],
         [-1.0, 1.0, 0.0],
         [-1.0, 0.0, 1.0]],
        dtype=float,
    )


def eval_FJ(x: np.ndarray, d: float, theta: float, k: float):
    n, r = x[:3], x[3:]
    L = L_red(k)
    F = np.r_[r * n * n - theta * n - d * (L @ n),
              2.0 - r - r * n * n - (L @ r)]
    J = np.block([
        [np.diag(2.0 * r * n - theta) - d * L, np.diag(n * n)],
        [-np.diag(2.0 * r * n), -np.eye(3) - np.diag(n * n) - L],
    ])
    return F, J


def full_star_abscissa(k_int: int, x: np.ndarray, d: float, theta: float, drop_zero: bool = False):
    """Exact spectral abscissa of the full 2(k+1)x2(k+1) star Jacobian.

    Because the (k-1) identical high leaves decouple into the 6x6 reduced
    Jacobian plus (k-2) identical 2x2 transverse leaf-difference blocks,
    computing both blocks reproduces the complete 2(k+1) spectrum to
    machine precision even at large k.
    """
    _, J6 = eval_FJ(x, d, theta, float(k_int))
    ev6 = np.linalg.eigvals(J6)
    nH, rH = x[1], x[4]
    J_tr = np.array(
        [[2.0 * rH * nH - theta - d, nH * nH],
         [-2.0 * rH * nH, -2.0 - nH * nH]],
        dtype=float,
    )
    ev_tr = np.linalg.eigvals(J_tr)
    all_ev = np.concatenate([ev6, np.repeat(ev_tr, max(0, k_int - 2))])
    if drop_zero:
        idx0 = int(np.argmin(np.abs(all_ev)))
        other = np.delete(all_ev, idx0)
        return float(other.real.max()), float(ev_tr.real.max())
    return float(all_ev.real.max()), float(ev6.real.max()), float(ev_tr.real.max())


def solve_organizer(k: float, x_init: np.ndarray, d_init: float, t_init: float):
    _, J0 = eval_FJ(x_init, d_init, t_init, k)
    U, _, Vt = np.linalg.svd(J0)
    c = Vt[-1].copy()
    if c[0] < 0:
        c = -c
    b = U[:, -1].copy()
    if b @ c < 0:
        b = -b

    def res(y):
        x, d, t = y[:6], y[6], y[7]
        F, J = eval_FJ(x, d, t, k)
        M = np.zeros((7, 7))
        M[:6, :6] = J
        M[:6, 6] = b
        M[6, :6] = c
        g = np.linalg.solve(M, np.r_[np.zeros(6), 1.0])[6]
        p = np.linalg.solve(M.T, np.r_[np.zeros(6), 1.0])[:6]
        Ft = np.r_[-x[:3], np.zeros(3)]
        return np.r_[F, g, p @ Ft]

    sol = root(res, np.r_[x_init, d_init, t_init], method="hybr", tol=1e-13)
    err = float(np.max(np.abs(res(sol.x))))
    if err > 1e-10:
        raise RuntimeError(f"Organizer solve failed at k={k}: err={err:.3e}")
    return sol.x[:6], float(sol.x[6]), float(sol.x[7]), err


def morse_diagnostics(k: float, x: np.ndarray, d: float, t: float) -> dict:
    F, J = eval_FJ(x, d, t, k)
    ev, V = np.linalg.eig(J)
    q = V[:, int(np.argmin(np.abs(ev)))].real
    if q[0] < 0:
        q = -q
    q /= np.linalg.norm(q)

    ep, P = np.linalg.eig(J.T)
    p = P[:, int(np.argmin(np.abs(ep)))].real
    p /= float(p @ q)

    Ft = np.r_[-x[:3], np.zeros(3)]
    Fd = np.r_[-(L_red(k) @ x[:3]), np.zeros(3)]
    h = np.linalg.solve(
        np.block([[J, q[:, None]], [p[None, :], np.zeros((1, 1))]]),
        np.r_[-Ft, 0.0],
    )[:6]

    n, r = x[:3], x[3:]

    def hess(a, b):
        v = 2.0 * r * a[:3] * b[:3] + 2.0 * n * (a[:3] * b[3:] + a[3:] * b[:3])
        return np.r_[v, -v]

    def xt(a):
        return np.r_[-a[:3], np.zeros(3)]

    aD = float(p @ Fd)
    A = float(p @ hess(q, q))
    B = float(p @ (hess(q, h) + xt(q)))
    C = float(p @ (hess(h, h) + 2.0 * xt(h)))
    Hdet = A * C - B * B
    alpha = 2.0 * aD * A / (-Hdet)

    # Patch-class decomposition of A = p^T F_xx[q, q]
    v_allee = 2.0 * r * q[:3] ** 2
    v_res = 4.0 * n * q[:3] * q[3:]
    v_tot = v_allee + v_res
    w_p = p[:3] - p[3:]
    A_parts = w_p * v_tot
    A_allee = w_p * v_allee
    A_res = w_p * v_res

    # Asymptote slopes dt/du of (1/2) A u^2 + B u t + (1/2) C t^2 = 0
    disc = np.sqrt(B * B - A * C)
    dt_du_steep = float((-B + disc) / C)
    dt_du_oblique = float((-B - disc) / C)

    # Exact hub resource drawdown ratio vs balance threshold R_h / (2 N_h)
    drawdown_ratio = float(-q[3] / q[0])
    balance_ratio = float(r[0] / (2.0 * n[0]))

    rec = dict(
        k=float(k),
        D_A=float(d),
        theta_A=float(t),
        residual=float(np.max(np.abs(F))),
        pFtheta=float(p @ Ft),
        state=[float(v) for v in x],
        q=[float(v) for v in q],
        p=[float(v) for v in p],
        a_D=aD,
        A=A,
        B=B,
        C=C,
        Hdet=Hdet,
        alpha=alpha,
        A_hub=float(A_parts[0]),
        A_high_leaves=float(A_parts[1]),
        A_low_leaf=float(A_parts[2]),
        A_hub_allee=float(A_allee[0]),
        A_hub_res=float(A_res[0]),
        v_hub_allee=float(v_allee[0]),
        v_hub_res=float(v_res[0]),
        v_hub_tot=float(v_tot[0]),
        w_p_hub=float(w_p[0]),
        drawdown_ratio=drawdown_ratio,
        balance_ratio=balance_ratio,
        dt_du_steep=dt_du_steep,
        dt_du_oblique=dt_du_oblique,
    )
    if abs(k - round(k)) < 1e-9:
        other_absc, tr_absc = full_star_abscissa(int(round(k)), x, d, t, drop_zero=True)
        rec["max_other_Re"] = other_absc
        rec["transverse_leaf_Re"] = tr_absc
    return rec


# ---------------------------------------------------------------------------
# 2. Exact fixed-D_N equilibrium branch tracing (PALC)
# ---------------------------------------------------------------------------
def palc_fixed_d(
    k_int: int,
    d: float,
    x_seed: np.ndarray,
    t_seed: float,
    ds: float = 0.0025,
    nsteps: int = 750,
    t_min: float = 0.88,
    t_max: float = 1.06,
    nh_max: float = 3.8,
):
    def F_y(y):
        return eval_FJ(y[:6], d, y[6], float(k_int))[0]

    def Jac_y(y):
        _, J = eval_FJ(y[:6], d, y[6], float(k_int))
        return np.hstack([J, np.r_[-y[:3], np.zeros(3)][:, None]])

    sol0 = root(lambda z: eval_FJ(z, d, t_seed, float(k_int))[0], x_seed, method="hybr", tol=1e-13)
    if np.max(np.abs(eval_FJ(sol0.x, d, t_seed, float(k_int))[0])) > 1e-9:
        return []
    y0 = np.r_[sol0.x, t_seed]
    _, _, Vt0 = np.linalg.svd(Jac_y(y0))
    t0 = Vt0[-1]

    def walk(sgn: float):
        y = y0.copy()
        tang = sgn * t0
        pts = []
        for _ in range(nsteps):
            _, _, Vt = np.linalg.svd(Jac_y(y))
            tn = Vt[-1]
            if np.dot(tn, tang) < 0:
                tn = -tn
            tang = tn / np.linalg.norm(tn)
            ev_all, ev_red, ev_tr = full_star_abscissa(k_int, y[:6], d, y[6], drop_zero=False)
            pts.append(
                dict(
                    theta=float(y[6]),
                    N_h=float(y[0]),
                    N_H=float(y[1]),
                    N_L=float(y[2]),
                    max_Re_full=ev_all,
                    max_Re_red=ev_red,
                    max_Re_trans=ev_tr,
                )
            )
            if y[6] < t_min or y[6] > t_max or y[0] < 0.05 or y[0] > nh_max:
                break
            yp = y + ds * tang
            sol = root(lambda z: np.r_[F_y(z), np.dot(z - yp, tang)], yp, method="hybr", tol=1e-12)
            if np.max(np.abs(F_y(sol.x))) > 1e-9:
                break
            y = sol.x
        return pts

    pts_full = list(reversed(walk(-1.0)[1:])) + walk(+1.0)
    # Orient so smaller theta comes first when distinct
    if len(pts_full) >= 2 and pts_full[0]["theta"] > pts_full[-1]["theta"]:
        pts_full = list(reversed(pts_full))
    return pts_full


def extract_folds(pts: list[dict]) -> list[dict]:
    folds = []
    for i in range(1, len(pts) - 1):
        t0, t1, t2 = pts[i - 1]["theta"], pts[i]["theta"], pts[i + 1]["theta"]
        if (t1 - t0) * (t2 - t1) < 0:
            kind = "right_fold" if t1 > t0 else "left_fold"
            folds.append(
                dict(
                    kind=kind,
                    theta=pts[i]["theta"],
                    N_h=pts[i]["N_h"],
                    N_H=pts[i]["N_H"],
                    red_stable_before=bool(pts[i - 1]["max_Re_red"] < 0),
                    red_stable_after=bool(pts[i + 1]["max_Re_red"] < 0),
                    full_stable_before=bool(pts[i - 1]["max_Re_full"] < 0),
                    full_stable_after=bool(pts[i + 1]["max_Re_full"] < 0),
                )
            )
    return folds


def collect_section(k_int: int, org: dict, d_val: float, t_win: float, nh_max: float = 3.6):
    xA = np.array(org["state"], float)
    dA, tA = org["D_A"], org["theta_A"]
    q = np.array(org["q"], float)
    _, J = eval_FJ(xA, dA, tA, float(k_int))
    p = np.array(org["p"], float)
    Ft = np.r_[-xA[:3], np.zeros(3)]
    h = np.linalg.solve(
        np.block([[J, q[:, None]], [p[None, :], np.zeros((1, 1))]]),
        np.r_[-Ft, 0.0],
    )[:6]

    seeds = [
        ("incoming", tA - 0.82 * t_win, xA - 0.82 * t_win * h - 0.02 * q),
        ("partner", tA + 0.72 * t_win, xA + 0.72 * t_win * h + 0.02 * q),
        ("upper_hub", tA + 0.15 * t_win, xA + 0.15 * t_win * h + 0.55 * q),
        ("lower_leaf", tA + 0.55 * t_win, xA + 0.55 * t_win * h - 0.45 * q),
    ]
    components = []
    for sname, ts, xs in seeds:
        pts = palc_fixed_d(
            k_int,
            d_val,
            xs,
            ts,
            ds=0.0022,
            nsteps=900,
            t_min=tA - t_win,
            t_max=tA + t_win,
            nh_max=nh_max,
        )
        if len(pts) < 10:
            continue
        mid = np.array([pts[len(pts) // 2]["theta"], pts[len(pts) // 2]["N_h"]])
        dup = False
        for comp in components:
            arr = np.array([[pt["theta"], pt["N_h"]] for pt in comp["points"]])
            if float(np.min(np.linalg.norm(arr - mid, axis=1))) < 0.012:
                dup = True
                break
        if not dup:
            components.append(
                dict(
                    seed_name=sname,
                    folds=extract_folds(pts),
                    points=pts,
                )
            )
    return dict(D_N=float(d_val), dD=float(d_val - dA), components=components)


# ---------------------------------------------------------------------------
# 3. Exact fold-curve & hysteresis-cusp continuation in (D_N, theta)
# ---------------------------------------------------------------------------
def find_nearby_cusp(k_val: float, xA: np.ndarray, dA: float, tA: float):
    """Trace the fold curve F=0, g=0 locally around (D_A, theta_A) to locate the
    nearest hysteresis cusp (where d(theta)/ds = 0 along the fold curve)."""
    _, J0 = eval_FJ(xA, dA, tA, k_val)
    U, _, Vt = np.linalg.svd(J0)
    c = Vt[-1].copy()
    if c[0] < 0:
        c = -c
    b = U[:, -1].copy()
    if b @ c < 0:
        b = -b

    def G_fold(y):
        x, d, t = y[:6], y[6], y[7]
        F, J = eval_FJ(x, d, t, k_val)
        M = np.zeros((7, 7))
        M[:6, :6] = J
        M[:6, 6] = b
        M[6, :6] = c
        g = np.linalg.solve(M, np.r_[np.zeros(6), 1.0])[6]
        return np.r_[F, g]

    def J_num(y, eps=1e-7):
        g0 = G_fold(y)
        J = np.zeros((7, 8))
        for i in range(8):
            yp = y.copy()
            yp[i] += eps
            J[:, i] = (G_fold(yp) - g0) / eps
        return J

    y0 = np.r_[xA, dA, tA]
    _, _, Vt0 = np.linalg.svd(J_num(y0))
    t0 = Vt0[-1]
    if t0[7] < 0:
        t0 = -t0

    def walk(sgn: float, ds: float = 0.002, nsteps: int = 350):
        y = y0.copy()
        tang = sgn * t0
        pts = []
        for _ in range(nsteps):
            _, _, Vt = np.linalg.svd(J_num(y))
            tn = Vt[-1]
            if np.dot(tn, tang) < 0:
                tn = -tn
            tang = tn / np.linalg.norm(tn)
            pts.append((float(y[6]), float(y[7]), float(y[0]), float(y[1])))
            if abs(y[6] - dA) > 0.015 or abs(y[7] - tA) > 0.045:
                break
            yp = y + ds * tang
            sol = root(lambda z: np.r_[G_fold(z), np.dot(z - yp, tang)], yp, method="hybr", tol=1e-11)
            if np.max(np.abs(G_fold(sol.x))) > 1e-8:
                break
            y = sol.x
        return pts

    fc = list(reversed(walk(-1.0)[1:])) + walk(+1.0)
    # Find turning point in theta closest to (dA, tA)
    best = None
    for i in range(1, len(fc) - 1):
        t0_, t1_, t2_ = fc[i - 1][1], fc[i][1], fc[i + 1][1]
        if (t1_ - t0_) * (t2_ - t1_) < 0:
            dist = abs(fc[i][0] - dA) + 0.1 * abs(fc[i][1] - tA)
            if best is None or dist < best[0]:
                best = (dist, fc[i])
    return dict(
        D_cusp=best[1][0] if best else None,
        theta_cusp=best[1][1] if best else None,
        N_h_cusp=best[1][2] if best else None,
        curve=[[p[0], p[1], p[2]] for p in fc],
    )


# ---------------------------------------------------------------------------
# 4. Exact degree-scaling curves D_x(k), D_A(k), D_C(fold), D_C(stab), D_C(lin)
# ---------------------------------------------------------------------------
def D_times(k: float) -> float:
    uk = (np.sqrt((k + 2.0) * (k + 10.0)) - (k + 2.0)) / 2.0
    return float(2.0 * np.sqrt(uk) * (uk - 1.0) / ((1.0 + uk) * (k + 1.0)))


def D_C_lin(k: float) -> float:
    sh = np.sqrt(1.0 + k / 2.0)
    sl = np.sqrt(2.0 * (k + 2.0) / (k + 3.0))
    return float((sh - sl) / (k - 1.0))


def D_C_single_source(k: float) -> float:
    sh = np.sqrt(1.0 + k / 2.0)
    sl = np.sqrt(2.0 * (k + 2.0) / (k + 3.0))

    def cap_h(d):
        return brentq(lambda th: th + d * k * th / (th + d) - sh, 0.05, sh + 1.0)

    def cap_l(d):
        return brentq(
            lambda th: th + d - d * d / (th + d + d * (k - 1.0) * th / (th + d)) - sl,
            0.05,
            sl + 1.0,
        )

    return float(brentq(lambda d: cap_h(d) - cap_l(d), 1e-4, 0.35))


def solve_fold_reduced(L: np.ndarray, x_init: np.ndarray, t_init: float, d: float):
    m = L.shape[0]

    def FJ(x, t):
        n, r = x[:m], x[m:]
        F = np.r_[r * n * n - t * n - d * (L @ n), 2.0 - r - r * n * n - (L @ r)]
        J = np.block([
            [np.diag(2.0 * r * n - t) - d * L, np.diag(n * n)],
            [-np.diag(2.0 * r * n), -np.eye(m) - np.diag(n * n) - L],
        ])
        return F, J

    _, J0 = FJ(x_init, t_init)
    U, _, Vt = np.linalg.svd(J0)
    c = Vt[-1].copy()
    b = U[:, -1].copy()
    if b @ c < 0:
        b = -b

    def res(y):
        F, J = FJ(y[: 2 * m], y[2 * m])
        M = np.zeros((2 * m + 1, 2 * m + 1))
        M[: 2 * m, : 2 * m] = J
        M[: 2 * m, 2 * m] = b
        M[2 * m, : 2 * m] = c
        g = np.linalg.solve(M, np.r_[np.zeros(2 * m), 1.0])[2 * m]
        return np.r_[F, g]

    sol = root(res, np.r_[x_init, t_init], method="hybr", tol=1e-13)
    err = float(np.max(np.abs(res(sol.x))))
    if err > 1e-9:
        return None, None, err
    return sol.x[: 2 * m], float(sol.x[2 * m]), err


def hub_leaf_crossings(k: int):
    """Compute exact full-system single-hub fold crossing D_C_fold and stable-equilibrium
    crossing D_C_stab (accounting for Hopf destabilization at k >= 10)."""
    Lh = np.array([[k, -k], [-1.0, 1.0]], float)
    Ll = np.array([[k, -1.0, -(k - 1.0)], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]], float)

    nh0 = np.sqrt((k + 2.0) / 2.0)
    xh, th = np.array([nh0, 0.0, 1.0, 1.5]), nh0
    G_ll = (k + 3.0) / (2.0 * (k + 2.0))
    nL0 = np.sqrt(1.0 / G_ll)
    rh0 = 2.0 * (k + 2.0) / (k + 3.0)
    xl, tl = np.array([0.0, nL0, 0.0, rh0, 1.0, 1.0 + 0.5 * rh0]), nL0

    # Walk d in fine steps of 0.002 to bracket D_C_fold
    d = 0.0
    step = 0.002
    prev = (0.0, xh.copy(), th, xl.copy(), tl)
    dc_fold = None
    dc_fold_theta = None
    while d < 0.22:
        dn = d + step
        xh_n, th_n, eh = solve_fold_reduced(Lh, xh, th, dn)
        xl_n, tl_n, el = solve_fold_reduced(Ll, xl, tl, dn)
        if xh_n is None or xl_n is None:
            break
        if th_n <= tl_n:
            lo, xh_lo, th_lo, xl_lo, tl_lo = prev
            hi = dn
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                xh_m, th_m, _ = solve_fold_reduced(Lh, xh_lo, th_lo, mid)
                xl_m, tl_m, _ = solve_fold_reduced(Ll, xl_lo, tl_lo, mid)
                if th_m > tl_m:
                    lo, xh_lo, th_lo, xl_lo, tl_lo = mid, xh_m, th_m, xl_m, tl_m
                else:
                    hi = mid
            dc_fold = 0.5 * (lo + hi)
            dc_fold_theta = th_lo
            break
        xh, th, xl, tl = xh_n, th_n, xl_n, tl_n
        prev = (dn, xh.copy(), th, xl.copy(), tl)
        d = dn

    # Also compute exact stable-equilibrium crossing D_C_stab:
    # at d, find max theta where upper single-hub equilibrium has max Re(eig) < 0,
    # and compare to leaf fold theta_leaf(d).
    def FJ_h(x, t, dv):
        n, r = x[:2], x[2:]
        F = np.r_[r * n * n - t * n - dv * (Lh @ n), 2.0 - r - r * n * n - (Lh @ r)]
        J = np.block([
            [np.diag(2.0 * r * n - t) - dv * Lh, np.diag(n * n)],
            [-np.diag(2.0 * r * n), -np.eye(2) - np.diag(n * n) - Lh],
        ])
        return F, J

    def leaf_th(dv):
        x_, t_ = np.array([0.0, nL0, 0.0, rh0, 1.0, 1.0 + 0.5 * rh0]), nL0
        for dd in np.linspace(0.0, dv, max(2, int(dv / 0.02) + 2))[1:]:
            x_, t_, _ = solve_fold_reduced(Ll, x_, t_, dd)
        return t_

    def hub_stable_at_leaf_th(dv):
        """Returns True iff a linearly stable single-hub equilibrium exists at theta = theta_leaf(dv)."""
        tl_ = leaf_th(dv)
        # Continue upper single-hub equilibrium from d=0 at fixed theta=tl_ up to d=dv!
        # At d=0, R_h N_h^2 = tl_ N_h and (2 - R_h) - R_h N_h^2 - k(R_h - (1+R_h/2)) = 0
        # => (1+k/2) R_h + tl_ N_h = 2+k => R_h = (2+k)/(1+k/2 + N_h^2) => 2 N_h/(1 + (2/(k+2)) N_h^2) = tl_
        # Upper root of (2/(k+2)) tl_ N_h^2 - 2 N_h + tl_ = 0:
        disc = 4.0 - 8.0 * tl_ * tl_ / (k + 2.0)
        if disc < 0:
            return False
        nh_0 = (2.0 + np.sqrt(disc)) / (4.0 * tl_ / (k + 2.0))
        rh_0 = tl_ / nh_0
        x_ = np.array([nh_0, 0.0, rh_0, 1.0 + 0.5 * rh_0])
        for dd in np.linspace(0.0, dv, max(4, int(dv / 0.005) + 2))[1:]:
            sol = root(lambda z: FJ_h(z, tl_, dd)[0], x_, method="hybr", tol=1e-13)
            if np.max(np.abs(FJ_h(sol.x, tl_, dd)[0])) > 1e-9 or sol.x[0] < 0.8:
                return False
            x_ = sol.x
        _, J = FJ_h(x_, tl_, dv)
        ev = np.linalg.eigvals(J).real.max()
        nL, rL = x_[1], x_[3]
        ev_tr = np.linalg.eigvals(
            np.array([[2.0 * rL * nL - tl_ - dv, nL * nL], [-2.0 * rL * nL, -2.0 - nL * nL]])
        ).real.max()
        return bool(max(ev, ev_tr) < 0.0)

    lo_s, hi_s = 0.01, (dc_fold if dc_fold is not None else 0.12)
    if hub_stable_at_leaf_th(lo_s) and not hub_stable_at_leaf_th(hi_s + 1e-4):
        hi_s = hi_s + 1e-4
        for _ in range(36):
            mid = 0.5 * (lo_s + hi_s)
            if hub_stable_at_leaf_th(mid):
                lo_s = mid
            else:
                hi_s = mid
        dc_stab = 0.5 * (lo_s + hi_s)
    else:
        dc_stab = dc_fold

    return dict(
        D_C_fold=float(dc_fold) if dc_fold is not None else None,
        D_C_stab=float(dc_stab) if dc_stab is not None else None,
        theta_C_fold=float(dc_fold_theta) if dc_fold_theta is not None else None,
    )


def main():
    s4 = json.loads(ORG_REF.read_text())
    x4 = np.array(s4["state"], float)
    d4 = float(s4["d"])
    t4 = float(s4["theta"])

    # 1. Fine continuous sweep k in [3, 15] (step 0.1) + integer continuation up to k=100
    sweep = {}
    x, d, t = x4.copy(), d4, t4
    for k in np.round(np.linspace(4.0, 3.0, 11), 4):
        x, d, t, _ = solve_organizer(float(k), x, d, t)
        sweep[float(k)] = morse_diagnostics(float(k), x, d, t)

    x, d, t = x4.copy(), d4, t4
    for k in np.round(np.linspace(4.0, 15.0, 111), 4)[1:]:
        x, d, t, _ = solve_organizer(float(k), x, d, t)
        sweep[float(k)] = morse_diagnostics(float(k), x, d, t)

    sweep_list = [sweep[k] for k in sorted(sweep.keys())]

    # Exact k_rev where A(k) = 0 (and k_hub0 where A_hub(k) = 0) via Brent
    def eval_A_at_k(k_val: float):
        # warm start from nearest grid point in sweep
        k_near = min(sweep.keys(), key=lambda z: abs(z - k_val))
        r0 = sweep[k_near]
        xk, dk, tk, _ = solve_organizer(k_val, np.array(r0["state"]), r0["D_A"], r0["theta_A"])
        return morse_diagnostics(k_val, xk, dk, tk)

    k_rev = float(brentq(lambda kv: eval_A_at_k(kv)["A"], 6.8, 6.9, xtol=1e-10))
    org_rev = eval_A_at_k(k_rev)
    k_hub0 = float(brentq(lambda kv: eval_A_at_k(kv)["A_hub"], 6.5, 6.7, xtol=1e-10))
    org_hub0 = eval_A_at_k(k_hub0)

    # Continue D_A up to k=100 for degree-scaling curve
    da_large = {int(round(k)): sweep[float(k)] for k in range(3, 16)}
    x, d, t = np.array(sweep[15.0]["state"]), sweep[15.0]["D_A"], sweep[15.0]["theta_A"]
    for k_int in range(16, 101):
        x, d, t, _ = solve_organizer(float(k_int), x, d, t)
        if k_int in (16, 18, 20, 25, 30, 40, 50, 60, 75, 100):
            da_large[k_int] = morse_diagnostics(float(k_int), x, d, t)

    # 2. Nearby hysteresis cusps for k = 3..15
    cusps = {}
    for k_int in range(3, 16):
        r = sweep[float(k_int)]
        c_info = find_nearby_cusp(float(k_int), np.array(r["state"]), r["D_A"], r["theta_A"])
        cusps[str(k_int)] = {
            "D_A": r["D_A"],
            "theta_A": r["theta_A"],
            "D_cusp": c_info["D_cusp"],
            "theta_cusp": c_info["theta_cusp"],
            "N_h_cusp": c_info["N_h_cusp"],
            "D_cusp_minus_D_A": (c_info["D_cusp"] - r["D_A"]) if c_info["D_cusp"] is not None else None,
        }

    # 3. Exact fixed-D_N branch sections for k=4 and k=15 (and k=8 for archival verification)
    sections = {}
    # k=4: D_A = 0.130809, D_cusp = 0.132794 -> show D_N = 0.1303 (< D_A) and D_N = 0.1313 (> D_A, inside fold gap!)
    sections["k4"] = dict(
        organizer=sweep[4.0],
        below=collect_section(4, sweep[4.0], 0.13030, t_win=0.032, nh_max=2.5),
        above=collect_section(4, sweep[4.0], 0.13130, t_win=0.032, nh_max=2.5),
    )
    # k=8: D_A = 0.087328, D_cusp = 0.087302 -> show D_N = 0.087315 (< D_A, inside gap) and D_N = 0.08780 (> D_A)
    sections["k8"] = dict(
        organizer=sweep[8.0],
        below=collect_section(8, sweep[8.0], 0.087315, t_win=0.025, nh_max=3.1),
        above=collect_section(8, sweep[8.0], 0.087800, t_win=0.025, nh_max=3.1),
    )
    # k=15: D_A = 0.054820, D_cusp = 0.053248 -> show D_N = 0.05410 (< D_A, inside wide gap!) and D_N = 0.05550 (> D_A)
    sections["k15"] = dict(
        organizer=sweep[15.0],
        below=collect_section(15, sweep[15.0], 0.05410, t_win=0.044, nh_max=3.45),
        above=collect_section(15, sweep[15.0], 0.05550, t_win=0.044, nh_max=3.45),
    )

    # 4. Exact degree scaling table for k = 3..100
    scaling_rows = []
    for k_int in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 25, 30, 40, 50, 60, 75, 100]:
        dx = D_times(float(k_int))
        da = da_large[k_int]["D_A"]
        dcl = D_C_lin(float(k_int))
        dcss = D_C_single_source(float(k_int)) if k_int <= 60 else None
        full_dc = hub_leaf_crossings(k_int) if k_int <= 30 else dict(D_C_fold=None, D_C_stab=None, theta_C_fold=None)
        scaling_rows.append(
            dict(
                k=k_int,
                D_times=dx,
                D_A=da,
                DA_over_Dx=da / dx,
                D_C_fold=full_dc["D_C_fold"],
                D_C_stab=full_dc["D_C_stab"],
                D_C_lin=dcl,
                D_C_single_source=dcss,
                asymptote_inv_sqrt2k=float(1.0 / np.sqrt(2.0 * k_int)),
                asymptote_Dtimes=float(2.0 * np.sqrt(2.0) / (3.0 * (k_int + 1.0))),
                max_other_Re=da_large[k_int]["max_other_Re"],
                A=da_large[k_int]["A"],
                alpha=da_large[k_int]["alpha"],
            )
        )

    out = dict(
        description=(
            "Exact star Morse organizer continuation, hub resource-buffering decomposition of "
            "the fold-gap orientation reversal A(k)=0 at k_rev, fixed-D_N equilibrium sections "
            "for k=4, 8, 15, hysteresis cusp locations, and degree-scaling verification up to k=100."
        ),
        k_rev=k_rev,
        organizer_at_k_rev=org_rev,
        k_hub_zero=k_hub0,
        organizer_at_k_hub_zero=org_hub0,
        continuous_sweep=sweep_list,
        cusps=cusps,
        sections=sections,
        scaling=scaling_rows,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")
    print(f"Exact k_rev (A=0):       k = {k_rev:.6f}, D_A = {org_rev['D_A']:.6f}, theta_A = {org_rev['theta_A']:.6f}")
    print(f"Exact k_hub0 (A_hub=0):  k = {k_hub0:.6f}, drawdown = {org_hub0['drawdown_ratio']:.5f}, R_h/(2N_h) = {org_hub0['balance_ratio']:.5f}")
    print("\nScaling summary:")
    for r in scaling_rows:
        if r["k"] in (3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50, 100):
            dcf = f"{r['D_C_fold']:.6f}" if r["D_C_fold"] else "   ---  "
            dcs = f"{r['D_C_stab']:.6f}" if r["D_C_stab"] else "   ---  "
            print(
                f"  k={r['k']:3d}: Dx={r['D_times']:.6f}  DA={r['D_A']:.6f} (DA/Dx={r['DA_over_Dx']:.4f})  "
                f"DC_fold={dcf}  DC_stab={dcs}  DC_lin={r['D_C_lin']:.6f}  alpha={r['alpha']:+.4f}"
            )


if __name__ == "__main__":
    main()
