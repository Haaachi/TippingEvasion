"""Sparse, pure-ODE continuation primitives for the BA resource-budget study.

States are y=(n,r), r=R/h, h=I/2, u=theta/h, and integration time is
tau=h*t.  Each relax call applies one conservative relative perturbation;
subsequent BDF chunks preserve the resulting trajectory without new noise.
Stationarity acceptance is separate from the full-Jacobian spectral check.
"""

from __future__ import annotations

import copy
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csr_matrix, diags
from scipy.sparse.linalg import ArpackNoConvergence, eigs, eigsh


class Model:
    def __init__(self, L_csr, DN, h):
        self.L = csr_matrix(L_csr, dtype=float)
        self.L.sum_duplicates()
        self.L.eliminate_zeros()
        self.L.sort_indices()
        if self.L.ndim != 2 or self.L.shape[0] != self.L.shape[1]:
            raise ValueError("L must be a square Laplacian")
        self.n = self.N = self.M = self.L.shape[0]
        if self.n < 2 or not np.isfinite(self.L.data).all():
            raise ValueError("L must be finite and have at least two nodes")
        self.DN, self.h = float(DN), float(h)
        if not np.isfinite(self.h) or self.h <= 0:
            raise ValueError("h=I/2 must be positive")
        if not np.isfinite(self.DN) or self.DN < 0:
            raise ValueError("DN must be nonnegative")
        scale = max(1.0, float(abs(self.L).sum(axis=1).max()))
        skew = self.L - self.L.T
        if skew.nnz and np.max(np.abs(skew.data)) > 1e-12 * scale:
            raise ValueError("L must be symmetric")
        if np.max(np.abs(np.asarray(self.L.sum(axis=1)).ravel())) > 1e-11 * scale:
            raise ValueError("L must have zero row sums")
        offdiag = self.L - diags(self.L.diagonal())
        if np.min(self.L.diagonal()) < 0 or (offdiag.nnz and np.max(offdiag.data) > 1e-12):
            raise ValueError("L must have nonpositive off-diagonal entries")
        self.dn = self.DN / self.h
        self.dr = 1.0 / self.h
        self._laplacian_values = None
        self._lambda_max = None

    def _state(self, y):
        y = np.asarray(y, dtype=float)
        if y.shape != (2 * self.n,) or not np.isfinite(y).all():
            raise ValueError("State must be a finite vector of length 2M")
        return y

    def rhs(self, t, y, u):
        n, r = y[:self.n], y[self.n:]
        q = r * n * n
        return np.concatenate((q - u * n - self.dn * (self.L @ n),
                               (2.0 - r - q - self.L @ r) / self.h))

    def jac(self, t, y, u):
        n, r = y[:self.n], y[self.n:]
        return bmat([
            [diags(2.0 * r * n - u) - self.dn * self.L, diags(n * n)],
            [diags(-2.0 * r * n / self.h),
             (-diags(1.0 + n * n) - self.L) / self.h],
        ], format="csc")

    def residual(self, y, u):
        """Infinity norm of the tau-time RHS, divided by max(1,abs(y))."""
        y = self._state(y)
        return float(np.max(np.abs(self.rhs(0.0, y, u)) / np.maximum(1.0, np.abs(y))))

    def stationary_residual(self, y, u, scaled=True):
        """Steady balance residual with the resource equation unscaled by h.

        The population equation remains in tau units. This supplementary
        diagnostic does not replace residual() in the acceptance criterion.
        """
        y = self._state(y)
        f = self.rhs(0.0, y, u)
        f[self.n:] *= self.h
        if scaled:
            f /= np.maximum(1.0, np.abs(y))
        return float(np.max(np.abs(f)))

    def heterogeneity(self, y):
        n, r = y[:self.n], y[self.n:]
        return float(max(np.max(np.abs(n - n.mean())) / max(1.0, abs(float(n.mean()))),
                         np.max(np.abs(r - r.mean())) / max(1.0, abs(float(r.mean())))))

    def homogeneous_growth(self, y, u):
        """Analytic two-field mode checks at the mean state.

        For a negative homogeneous trace, the determinant is a convex
        quadratic in the Laplacian eigenvalue. Its nearest spectral point,
        together with the two endpoints, determines whether a growing mode
        exists. The reported growth is the largest checked modal growth,
        not an assertion about its maximizer away from the neutral curve.
        """
        n = float(np.mean(y[:self.n]))
        r = float(np.mean(y[self.n:]))
        a, b = 2.0 * r * n - u, n * n
        c, e = -2.0 * r * n / self.h, -(1.0 + n * n) / self.h
        info = {"converged": False, "growth": None, "modes": [], "reason": ""}
        try:
            if self.n <= 100:
                if self._laplacian_values is None:
                    self._laplacian_values = np.linalg.eigvalsh(self.L.toarray())
                lam = np.maximum(self._laplacian_values, 0.0)
                info["method"] = "all_laplacian_modes"
            else:
                v0 = np.sin(np.arange(self.n, dtype=float) + 0.731)
                if self._lambda_max is None:
                    self._lambda_max = float(eigsh(
                        self.L, k=1, which="LA", v0=v0, tol=1e-9,
                        maxiter=2000, return_eigenvectors=False)[0])
                lam = [0.0, self._lambda_max]
                if self.dn > 0:
                    vertex = (self.dr * a + self.dn * e) / (2.0 * self.dn * self.dr)
                    if 0.0 < vertex < self._lambda_max:
                        # Offset avoids a singular factorization at an exact eigenvalue.
                        sigma = vertex + 1e-10 * max(1.0, self._lambda_max)
                        near, vectors = eigsh(self.L, k=2, sigma=sigma, which="LM",
                                              v0=v0, tol=1e-9, maxiter=2000)
                        err = np.linalg.norm(self.L @ vectors - vectors * near, axis=0)
                        if np.max(err / np.maximum(1.0, np.abs(near))) > 1e-6:
                            raise RuntimeError("Laplacian near-vertex residual failed")
                        lam.extend(near.tolist())
                lam = np.maximum(np.asarray(lam), 0.0)
                info["method"] = "spectral_endpoints_and_determinant_vertex"
            traces = a + e - (self.dn + self.dr) * lam
            determinants = ((a - self.dn * lam) * (e - self.dr * lam) - b * c)
            roots = np.lib.scimath.sqrt(traces * traces - 4.0 * determinants)
            growth = 0.5 * (traces + np.real(roots))
            info.update(converged=True, growth=float(np.max(growth)),
                        modes=lam.tolist(), modal_growth=growth.tolist())
        except (ArpackNoConvergence, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            info["reason"] = type(exc).__name__ + ": " + str(exc)
        return info


def _perturb_once(y, rng, M, epsilon):
    if not np.isfinite(epsilon) or not 0 <= epsilon < 1:
        raise ValueError("epsilon must lie in [0,1)")
    z = y.copy()
    for sl in (slice(0, M), slice(M, 2 * M)):
        total = float(z[sl].sum())
        if total == 0.0 or epsilon == 0.0:
            continue
        if total < 0.0:
            raise ValueError("A perturbed field must have nonnegative total")
        v = rng.uniform(-1.0, 1.0, M)
        v -= np.dot(z[sl], v) / total
        v /= max(1.0, float(np.max(np.abs(v))))
        z[sl] *= 1.0 + epsilon * v
    return z


def _thin_trace(times, states, limit=100):
    if len(times) > limit:
        indices = np.unique(np.rint(np.linspace(0, len(times) - 1, limit)).astype(int))
        times = [times[i] for i in indices]
        states = [states[i] for i in indices]
    return times, states


def _extinction_reason(model, y, u):
    n, r = y[:model.n], y[model.n:]
    if np.max(np.abs(n)) < 1e-8 and np.max(np.abs(r - 2.0)) < 1e-6:
        return "population_and_resource_tolerances"
    if np.min(y) >= 0.0 and u > 0.0:
        nmax, rbound = float(np.max(n)), max(2.0, float(np.max(r)))
        if nmax < 1e-7 and nmax <= u / (2.0 * rbound):
            # Resource max remains <=rbound. At a population maximum,
            # nmax' <=rbound*nmax^2-u*nmax <=-u*nmax/2 thereafter.
            return "invariant_small_population_decay_certificate"
    return None


def relax(model, u, y0, rng, epsilon=1e-5, rtol=2e-8,
          atol=2e-10, max_dwell=2e5):
    """Relax one pressure point; stationarity is spectrally postchecked later."""
    started = time.monotonic()
    initial = model._state(y0).copy()
    if not np.isfinite(u) or u <= 0 or not np.isfinite(max_dwell) or max_dwell <= 0:
        raise ValueError("u and max_dwell must be finite and positive")
    if np.min(initial) < -1e-8:
        raise ValueError("Initial state has a substantial negative component")
    y = _perturb_once(initial, rng, model.n, epsilon)
    perturbed = y.copy()
    rng_after = copy.deepcopy(rng.bit_generator.state)
    field_total_errors = [float(y[:model.n].sum() - initial[:model.n].sum()),
                          float(y[model.n:].sum() - initial[model.n:].sum())]
    elapsed = 0.0
    nfev = njev = nlu = chunks = 0
    trace_time, trace_state = [0.0], [y.copy()]
    status, reason = "unresolved", "maximum_tau_dwell"
    residual = model.residual(y, u)
    tail = float("inf")
    min_state = float(np.min(y))
    hom_info = None
    extinction = _extinction_reason(model, y, u)
    if extinction:
        status, reason = "extinct", extinction

    while status == "unresolved" and elapsed < max_dwell:
        duration = min(100.0 if chunks == 0 else 500.0, max_dwell - elapsed)
        previous = y.copy()
        try:
            sol = solve_ivp(lambda t, x: model.rhs(t, x, u),
                            (0.0, duration), previous, method="BDF",
                            jac=lambda t, x: model.jac(t, x, u),
                            rtol=rtol, atol=atol, dense_output=True)
        except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
            status, reason = "failed", type(exc).__name__ + ": " + str(exc)
            break
        nfev += int(sol.nfev)
        njev += int(sol.njev)
        nlu += int(sol.nlu)
        achieved = float(sol.t[-1])
        if sol.y.size:
            y = sol.y[:, -1].copy()
        chunks += 1
        if sol.sol is not None and achieved > 0.0:
            sample_t = np.linspace(0.0, achieved, 12)
            sample_y = sol.sol(sample_t).T
            if np.isfinite(sample_y).all():
                min_state = min(min_state, float(np.min(sample_y)))
            trace_time.extend((elapsed + sample_t[1:]).tolist())
            trace_state.extend(row.copy() for row in sample_y[1:])
            trace_time, trace_state = _thin_trace(trace_time, trace_state)
        elapsed += achieved
        if not sol.success or not np.isfinite(y).all() or not np.isfinite(sol.y).all():
            status, reason = "failed", "BDF: " + str(sol.message)
            break
        tail_y = sol.sol(np.linspace(0.8 * achieved, achieved, 7)).T
        min_state = min(min_state, float(np.min(sol.y)), float(np.min(tail_y)))
        if min_state < -1e-8:
            status, reason = "failed", "substantial_negative_state"
            break
        residual = model.residual(y, u)
        scale = np.maximum(1.0, np.abs(y))
        tail = float(np.max(np.ptp(tail_y, axis=0) / scale))
        extinction = _extinction_reason(model, y, u)
        if extinction:
            status, reason = "extinct", extinction
            break
        if residual < 2e-8 and tail < 2e-6:
            heterogeneity = model.heterogeneity(y)
            if heterogeneity < 1e-5:
                hom_info = model.homogeneous_growth(y, u)
                if not hom_info["converged"]:
                    status, reason = "stationary", "homogeneous_spectral_check_unresolved"
                    break
                if hom_info["growth"] > 0.0:
                    reason = "positive_homogeneous_modal_growth"
                    if heterogeneity < 1e-12:
                        status = "unstable_stationary"
                        reason = "positive_growth_with_roundoff_level_spatial_signal"
                        break
                    # Preserve the exact one-kick trajectory while the mode grows.
                    continue
                status, reason = "homogeneous", "stationary_homogeneous_modal_check"
            else:
                status, reason = "pattern", "stationary_pattern_spectrum_pending"
            break

    if status == "unresolved" and hom_info and hom_info.get("growth", -1.0) > 0.0:
        reason = "maximum_tau_dwell_after_positive_homogeneous_growth"
    if np.isfinite(y).all():
        residual = model.residual(y, u)
        balance_residual = model.stationary_residual(y, u)
        heterogeneity = model.heterogeneity(y)
    else:
        residual = balance_residual = heterogeneity = float("inf")
    diagnostics = {
        "reason": reason, "residual": residual,
        "stationary_balance_residual": balance_residual,
        "tail_range": tail if np.isfinite(tail) else None,
        "heterogeneity": heterogeneity,
        "min_state": min_state, "tau_dwell": elapsed,
        "physical_dwell": elapsed / model.h,
        "nfev": nfev, "njev": njev, "nlu": nlu, "chunks": chunks,
        "wall_seconds": time.monotonic() - started,
        "epsilon": epsilon, "perturbations": 1 if epsilon > 0 else 0,
        "field_total_errors": field_total_errors,
        "homogeneous_modal_check": hom_info,
        "full_jacobian_spectrum": "not_checked_in_relax",
        "high_density_count": int(np.sum(y[:model.n] > 1.0)),
    }
    return {"y": y, "status": status, "diagnostics": diagnostics,
            "trace_time": np.asarray(trace_time), "trace_state": np.asarray(trace_state),
            "initial_state": initial, "perturbed_initial": perturbed,
            "rng_state_after_perturbation": rng_after,
            "tau_dwell": elapsed, "nfev": nfev, "nlu": nlu,
            "residual": residual,
            "tail_range": tail if np.isfinite(tail) else None}


def spectral_check(model, y, u):
    """Full-Jacobian numerical stability check, without a dense large-M fallback."""
    y = model._state(y)
    J = model.jac(0.0, y, u)
    started = time.monotonic()
    converged, reason = True, ""
    vectors = None
    try:
        if model.n <= 100:
            values = np.linalg.eigvals(J.toarray())
            method = "dense_full_spectrum"
        else:
            method = "sparse_ARPACK_LR_k4"
            k = min(4, J.shape[0] - 2)
            j = np.arange(J.shape[0], dtype=float)
            v0 = np.cos(np.sqrt(2.0) * j) + np.sin(np.sqrt(3.0) * j)
            values, vectors = eigs(J, k=k, which="LR", tol=1e-6,
                                  maxiter=2000, ncv=max(30, 2 * k + 1), v0=v0)
    except ArpackNoConvergence as exc:
        method = "sparse_ARPACK_LR_k4"
        converged, reason = False, str(exc)
        values, vectors = exc.eigenvalues, exc.eigenvectors
    except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        method = "dense_full_spectrum" if model.n <= 100 else "sparse_ARPACK_LR_k4"
        converged, reason = False, type(exc).__name__ + ": " + str(exc)
        values = np.empty(0, dtype=complex)
    values = np.asarray(values if values is not None else [], dtype=complex)
    if vectors is not None and len(values):
        norms = np.linalg.norm(vectors, axis=0)
        errors = np.linalg.norm(J @ vectors - vectors * values, axis=0)
        errors /= norms * np.maximum(1.0, np.abs(values))
        residual_ok = bool(np.isfinite(errors).all() and np.max(errors) < 1e-5)
    elif method == "dense_full_spectrum" and len(values):
        errors, residual_ok = np.empty(0), True
    else:
        errors, residual_ok = np.empty(0), False
    alpha = float(np.max(values.real)) if len(values) else None
    if alpha is not None and residual_ok and alpha > 1e-8:
        status = "unstable"
    elif converged and residual_ok and alpha is not None:
        status = "stable" if alpha < -1e-8 else "marginal"
    else:
        status = "unresolved"
    return {"status": status, "stable": status == "stable",
            "converged": converged, "method": method, "reason": reason,
            "spectral_abscissa": alpha, "alpha": alpha,
            "eigenvalues_real": values.real.tolist(), "eigenvalues_imag": values.imag.tolist(),
            "relative_eigen_residuals": errors.tolist(), "residual_ok": residual_ok,
            "wall_seconds": time.monotonic() - started,
            "spectrum_time_unit": "tau=h*t", "maxiter": 2000, "tol": 1e-6}
