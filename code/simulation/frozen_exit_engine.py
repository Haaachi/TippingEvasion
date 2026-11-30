"""Actual ODE continuation from a saved state to observed extinction.

No equilibrium solver, predicted threshold, or prescribed core enters this
engine. State order is n[0:N], R[0:N]; transport uses the raw symmetric L.
Checkpoints are local compressed JSON, never pickle, and are atomically
replaced. A wall-time checkpoint resumes the pending pressure without a new
perturbation. Completed scientific stops (extinction, censoring, dwell limit)
remain terminal when reopened with the same protocol.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp

ENGINE_VERSION = "ode-exit/1.0"
STATUS_CODE = {"unresolved": 0, "homogeneous": 1, "pattern": 2,
               "extinct": 3, "failed": 4}
DEFAULT_PROTOCOL = {
    "theta_step": .005, "theta_cap": 6., "epsilon": 1e-5,
    "rtol": 2e-9, "atol": 2e-11, "max_step": 10.,
    "initial_chunk": 200., "initial_chunk_until": 800.,
    "subsequent_chunk": 1000., "late_chunk_after": 40000.,
    "late_chunk": 10000., "late_max_step": 100.,
    "max_dwell": 2e6, "max_wall_seconds": 300.,
    "residual_tolerance": 1e-9, "stable_margin": 1e-8,
    "tail_tolerance": 1e-7, "pattern_tolerance": 1e-5,
    "extinction_n_tolerance": 1e-8, "extinction_R_tolerance": 1e-7,
    "negative_tolerance": 1e-7, "tail_fraction": .2,
    "tail_samples": 21, "trace_samples_per_chunk": 17,
    "max_trace_samples_per_step": 256, "max_trace_events": 12,
    "max_diagnostics_per_trace": 128,
    "transition_relative_distance": .05,
    "bdf_fallback_after": 40000., "bdf_max_dwell": 40000.,
    "checkpoint_every_steps": 25, "checkpoint_interval_seconds": 15.,
    # Execution-only bound, useful for controlled checkpoint tests/workers.
    "max_steps_per_call": None,
}
_EXECUTION_KEYS = {"max_wall_seconds", "checkpoint_every_steps",
                   "checkpoint_interval_seconds", "max_steps_per_call"}


def _plain(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, np.generic): return obj.item()
    if isinstance(obj, dict): return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_plain(v) for v in obj]
    return obj


def _number(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _protocol(overrides):
    p = copy.deepcopy(DEFAULT_PROTOCOL)
    if overrides:
        unknown = set(overrides) - set(p)
        if unknown: raise ValueError(f"Unknown exit protocol keys: {sorted(unknown)}")
        p.update(copy.deepcopy(overrides))
    for k, v in p.items():
        if k == "max_steps_per_call" and v is None: continue
        if not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
            raise ValueError(f"{k} must be finite and positive")
    for k in ["tail_samples", "trace_samples_per_chunk", "max_trace_samples_per_step",
              "max_trace_events", "max_diagnostics_per_trace", "checkpoint_every_steps"]:
        if int(p[k]) != p[k]: raise ValueError(f"{k} must be integer")
        p[k] = int(p[k])
    if p["max_steps_per_call"] is not None:
        if int(p["max_steps_per_call"]) != p["max_steps_per_call"]:
            raise ValueError("max_steps_per_call must be integer")
        p["max_steps_per_call"] = int(p["max_steps_per_call"])
    if not 0 < p["epsilon"] < 1 or not 0 < p["tail_fraction"] < 1:
        raise ValueError("epsilon and tail_fraction must lie in (0,1)")
    if p["max_trace_events"] < 4 or p["max_trace_samples_per_step"] < 32:
        raise ValueError("Require >=4 trace events and >=32 samples per trace")
    if p["tail_samples"] < 3 or p["trace_samples_per_chunk"] < 3:
        raise ValueError("Require >=3 tail and trace samples")
    return p


class Model:
    def __init__(self, adjacency, du, dv):
        self.A = np.asarray(adjacency, dtype=np.float64)
        A = self.A
        if A.ndim != 2 or A.shape[0] != A.shape[1] or len(A) < 2:
            raise ValueError("Adjacency must be square with >=2 nodes")
        if not np.isfinite(A).all() or A.min() < 0:
            raise ValueError("Adjacency must be finite and nonnegative")
        if not np.allclose(A, A.T, rtol=0, atol=1e-12):
            raise ValueError("Require symmetric adjacency")
        if not np.allclose(np.diag(A), 0, rtol=0, atol=1e-12):
            raise ValueError("Self-edges unsupported")
        if not np.isfinite(du) or du < 0 or not np.isfinite(dv) or dv != 1.:
            raise ValueError("This fixed-resource-clock campaign requires Du>=0, Dv=1")
        self.N = len(A); self.du = float(du); self.dv = float(dv)
        self.L = np.diag(A.sum(1)) - A
        seen, stack = {0}, [0]
        while stack:
            for j in np.flatnonzero(A[stack.pop()] > 0):
                if int(j) not in seen: seen.add(int(j)); stack.append(int(j))
        if len(seen) != self.N: raise ValueError("Require a connected graph")

    def field(self, y, theta):
        n, R = y[:self.N], y[self.N:]; q = R*n*n
        return np.r_[q-theta*n-self.du*(self.L@n), 2-R-q-self.dv*(self.L@R)]

    def jac(self, y, theta):
        n, R = y[:self.N], y[self.N:]
        return np.block([[np.diag(2*R*n-theta)-self.du*self.L, np.diag(n*n)],
                         [np.diag(-2*R*n), -np.diag(1+n*n)-self.dv*self.L]])

    def diagnostics(self, y, theta):
        residual = float(np.max(abs(self.field(y, theta))))
        alpha = float(np.max(np.linalg.eigvals(self.jac(y, theta)).real))
        delta = float(max(np.max(abs(y[:self.N]-y[:self.N].mean())),
                          np.max(abs(y[self.N:]-y[self.N:].mean()))))
        return residual, alpha, delta

    def extinct(self, y, p):
        return (np.max(abs(y[:self.N])) < p["extinction_n_tolerance"]
                and np.max(abs(y[self.N:]-2)) < p["extinction_R_tolerance"])


def _perturb(y, rng, N, epsilon):
    z = y.copy()
    for sl in [slice(0, N), slice(N, 2*N)]:
        total = z[sl].sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Cannot perturb a nonpositive-total field")
        v = rng.uniform(-1, 1, N)
        v -= np.dot(z[sl], v)/total
        v /= max(1., np.max(abs(v)))
        z[sl] *= 1 + epsilon*v
    return z


def _thin(t, yy, limit):
    """Bound memory, retaining early/late and large state changes."""
    t = np.asarray(t, dtype=float); yy = np.asarray(yy, dtype=float)
    if len(t) <= limit: return t.tolist(), yy.tolist()
    nedge = min(16, limit//8)
    fixed = np.unique(np.r_[np.arange(nedge), np.arange(len(t)-nedge, len(t)),
                            np.linspace(0, len(t)-1, limit//2, dtype=int)])
    scales = np.maximum(1., np.max(abs(yy), axis=0))
    jump = np.max(abs(np.diff(yy, axis=0))/scales, axis=1)
    room = limit-len(fixed)
    candidates = np.argsort(jump, kind="stable")[::-1] + 1
    chosen = set(int(i) for i in fixed)
    for i in candidates:
        if len(chosen) >= limit: break
        chosen.add(int(i))
    idx = np.asarray(sorted(chosen), dtype=int)
    return t[idx].tolist(), yy[idx].tolist()


def _trim_diags(rows, limit):
    if len(rows) <= limit: return rows
    return [rows[int(i)] for i in np.linspace(0, len(rows)-1, limit, dtype=int)]


def _checkpoint(path, identity, state):
    if path is None: return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    payload = json.dumps(_plain({"identity": identity, "state": state}),
                         separators=(",", ":"), allow_nan=True)
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, checkpoint_json=np.asarray(payload))
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)


def _load_checkpoint(path, identity):
    if path is None or not Path(path).exists(): return None
    with np.load(path, allow_pickle=False) as saved:
        obj = json.loads(str(saved["checkpoint_json"].item()))
    if obj.get("identity") != identity:
        raise ValueError("Checkpoint identity differs from requested graph/start/protocol")
    return obj["state"]


def _make_active(theta, before, initial, rng_after, same_pressure=False, dwell=0.):
    return {"theta": float(theta), "preperturb": before.tolist(),
            "perturbed_initial": initial.tolist(), "y": initial.tolist(),
            "dwell": float(dwell), "inherited_dwell": float(dwell),
            "nfev": 0, "njev": 0, "chunks": 0,
            "residual": None, "spectral_abscissa": None, "tail_range": None,
            "heterogeneity": None, "status": "unresolved", "reason": "maximum_dwell",
            "rng_state_after_perturbation": copy.deepcopy(rng_after),
            "no_new_perturbation": bool(same_pressure), "method": "LSODA",
            "fallback_attempted": False, "fallback_dwell": 0.,
            "fallback_reason": None, "failed_solver_attempts": [],
            "trace_time": [float(dwell)], "trace_state": [initial.tolist()],
            "trace_diagnostics": [], "trace_samples_before_compaction": 1}


def _row(active, index, parent, partial=False):
    keys = ["theta", "status", "reason", "dwell", "inherited_dwell", "nfev", "njev",
            "chunks", "residual", "spectral_abscissa", "tail_range", "heterogeneity",
            "rng_state_after_perturbation", "no_new_perturbation", "method",
            "fallback_attempted", "fallback_dwell", "fallback_reason",
            "failed_solver_attempts", "trace_samples_before_compaction"]
    row = {k: copy.deepcopy(active[k]) for k in keys}
    row.update(index=int(index), parent_index=int(parent),
               equilibrium_at_this_theta=row["status"] in ["homogeneous", "pattern"],
               partial_checkpoint=bool(partial))
    return row


def _relax(active, M, p, stop_requested, save_active):
    """Mutates only one pressure. Returns True on a resumable execution stop."""
    dwell_limit = active["inherited_dwell"] + p["max_dwell"]
    while active["dwell"] < dwell_limit:
        if stop_requested():
            active["status"] = "unresolved"; active["reason"] = "run_wall_time_limit"
            save_active(); return True
        elapsed = active["dwell"]
        chunk = (p["initial_chunk"] if elapsed < p["initial_chunk_until"] else
                 p["subsequent_chunk"] if elapsed < p["late_chunk_after"] else p["late_chunk"])
        duration = min(chunk, dwell_limit-elapsed)
        if active["method"] == "BDF":
            remaining = p["bdf_max_dwell"]-active["fallback_dwell"]
            if remaining <= 0:
                active["reason"] = "bdf_fallback_dwell_limit"; break
            duration = min(duration, remaining)
        y0 = np.asarray(active["y"], dtype=float)
        max_step = p["max_step"] if elapsed < p["late_chunk_after"] else p["late_max_step"]
        # A fallback restarts the IVP from the identical chunk initial state.
        # It never prepares or projects an equilibrium.
        try:
            sol = solve_ivp(lambda t,y: M.field(y, active["theta"]),
                            (0., duration), y0, method=active["method"],
                            jac=lambda t,y: M.jac(y, active["theta"]),
                            rtol=p["rtol"], atol=p["atol"], max_step=max_step,
                            dense_output=True)
            active["nfev"] += int(sol.nfev); active["njev"] += int(sol.njev)
            valid = sol.success and np.isfinite(sol.y).all()
            if not valid:
                reason = "solver_failure:" + str(sol.message)
                # Keep the actual failed terminal state even if the fallback
                # is restarted from a known-valid chunk boundary.
                active["failed_solver_attempts"].append({"method": active["method"],
                    "start_dwell": float(elapsed), "solver_time": float(sol.t[-1]),
                    "terminal_state": sol.y[:, -1].tolist(), "reason": reason})
                if not active["fallback_attempted"]:
                    active.update(method="BDF", fallback_attempted=True,
                                  fallback_reason=reason); continue
                active["y"] = sol.y[:, -1].tolist()
                active["dwell"] = float(elapsed + sol.t[-1])
                active["status"] = "failed"; active["reason"] = reason; break
            st = np.linspace(0., duration, p["trace_samples_per_chunk"])
            if active["chunks"] == 0:
                st = np.unique(np.r_[st, np.geomspace(min(1e-3, duration), duration, 21)])
            sy = sol.sol(st).T
            y = sol.y[:, -1].copy()
            tail_t = np.linspace((1-p["tail_fraction"])*duration, duration, p["tail_samples"])
            tail_y = sol.sol(tail_t).T
            active["y"] = y.tolist(); active["dwell"] += float(duration)
            active["chunks"] += 1
            if active["method"] == "BDF": active["fallback_dwell"] += float(duration)
            active["trace_time"].extend((elapsed+st[1:]).tolist())
            active["trace_state"].extend(sy[1:].tolist())
            active["trace_samples_before_compaction"] += len(st)-1
            active["trace_time"], active["trace_state"] = _thin(
                active["trace_time"], active["trace_state"], p["max_trace_samples_per_step"])
            if min(float(sy.min()), float(sol.y.min()), float(tail_y.min())) < -p["negative_tolerance"]:
                active["status"] = "failed"; active["reason"] = "positivity_failure"; break
            residual, alpha, delta = M.diagnostics(y, active["theta"])
            tail = float(np.max(np.ptp(tail_y, axis=0)))
            active.update(residual=_number(residual), spectral_abscissa=_number(alpha),
                          heterogeneity=_number(delta), tail_range=_number(tail))
            active["trace_diagnostics"].append([active["dwell"], delta, residual, alpha, tail])
            active["trace_diagnostics"] = _trim_diags(active["trace_diagnostics"], p["max_diagnostics_per_trace"])
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError) as exc:
            reason = type(exc).__name__ + ":" + str(exc)
            if not active["fallback_attempted"]:
                active.update(method="BDF", fallback_attempted=True, fallback_reason=reason)
                continue
            active["status"] = "failed"; active["reason"] = reason; break
        if M.extinct(y, p):
            active.update(status="extinct", reason="population_and_resource_extinction_tolerances")
            break
        if residual < p["residual_tolerance"] and alpha < -p["stable_margin"] and tail < p["tail_tolerance"]:
            active.update(status="pattern" if delta > p["pattern_tolerance"] else "homogeneous",
                          reason="stable_equilibrium")
            break
        # Stable and motionless but RHS stalls near solver accuracy: try a
        # bounded alternate IVP solver, with the exact state and no new noise.
        if (not active["fallback_attempted"] and active["dwell"] >= p["bdf_fallback_after"]
                and alpha < -p["stable_margin"] and tail < 10*p["tail_tolerance"]
                and p["residual_tolerance"] <= residual < 100*p["residual_tolerance"]):
            active.update(method="BDF", fallback_attempted=True, fallback_reason="numerical_residual_floor")
        save_active()
    if active["status"] == "unresolved":
        diags = np.asarray(active["trace_diagnostics"], dtype=float)
        # A flag for further study, never a Hopf classification or acceptance.
        if len(diags) >= 8:
            tail = diags[-8:, 4]
            if (np.all(tail > p["tail_tolerance"]) and np.all(np.isfinite(tail))
                    and np.max(tail)/max(np.min(tail), 1e-300) < 2):
                active["reason"] += ":persistent_variation_candidate"
    return False


def run_exit(A, du, dv, seed, start_theta, start_state, rng_state,
             parent_metadata=None, protocol=None, checkpoint_path=None):
    """Continue one saved pressure history; return metadata and NumPy arrays.

    ``rng_state`` is a PCG64 state dictionary; None explicitly starts a new
    seeded stream, which is recorded as such. ``parent_metadata`` may request
    ``resume_same_pressure=True`` and supply prior ``dwell`` and
    ``start_status='unresolved'``. Otherwise the first new pressure is
    start_theta+theta_step. ``checkpoint_path`` denotes one atomic NPZ file.
    Execution-only limits can be changed on resume; scientific settings may
    not silently change. Successful reopening of a completed checkpoint is
    read-only and returns the same scientific result.
    """
    p = _protocol(protocol); M = Model(A, du, dv); N = M.N
    start_theta = float(start_theta); initial = np.asarray(start_state, dtype=float)
    if not np.isfinite(start_theta) or start_theta < 0 or start_theta > p["theta_cap"]:
        raise ValueError("Require 0<=start_theta<=theta_cap")
    if initial.shape != (2*N,) or not np.isfinite(initial).all():
        raise ValueError("start_state must be a finite length2N vector")
    if initial.min() < -p["negative_tolerance"]:
        raise ValueError("Parent state violates positivity tolerance")
    parent_metadata = copy.deepcopy(_plain(parent_metadata or {}))
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    if rng_state is not None:
        if rng_state.get("bit_generator") != "PCG64": raise ValueError("Require PCG64 RNG state")
        rng.bit_generator.state = copy.deepcopy(rng_state)
    initial_rng = copy.deepcopy(rng.bit_generator.state)
    identity_blob = {"schema": ENGINE_VERSION, "A": hashlib.sha256(M.A.tobytes()).hexdigest(),
        "Du": float(du), "Dv": float(dv), "seed": int(seed), "theta": start_theta,
        "initial_state_sha256": hashlib.sha256(initial.tobytes()).hexdigest(),
        "rng_initial_state": initial_rng, "parent_metadata": parent_metadata,
        "protocol": {k:v for k,v in p.items() if k not in _EXECUTION_KEYS}}
    identity = hashlib.sha256(json.dumps(identity_blob, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    saved = _load_checkpoint(checkpoint_path, identity)
    S = saved if saved is not None else {"records": [], "states": [], "preperturb": [],
        "perturbed": [], "trace_bank": {}, "event_candidates": [], "active": None,
        "rng_state": initial_rng, "terminal_status": None, "reason": None,
        "wall_seconds_prior": 0., "resume_count": 0, "checkpoint_writes": 0}
    rng.bit_generator.state = copy.deepcopy(S["rng_state"])
    if saved is not None: S["resume_count"] += 1
    t0 = time.monotonic(); last_checkpoint = t0; completed_this_call = 0

    if saved is None:
        residual, alpha, delta = M.diagnostics(initial, start_theta)
        source_status = parent_metadata.get("start_status")
        if source_status not in STATUS_CODE:
            source_status = ("extinct" if M.extinct(initial, p) else
                             "pattern" if delta > p["pattern_tolerance"] else "homogeneous")
        parent_row = _row(_make_active(start_theta, initial, initial, initial_rng,
                          True, float(parent_metadata.get("dwell", 0.))), 0, -1)
        parent_row.update(status=source_status, reason="inherited_parent_state",
            stage="inherited_parent", inherited_parent=True,
            residual=_number(residual), spectral_abscissa=_number(alpha),
            heterogeneity=_number(delta), tail_range=parent_metadata.get("tail_range"),
            equilibrium_at_this_theta=source_status in ["homogeneous", "pattern"],
            source_acceptance_inherited=True,
            state_change_rms=0., event_candidate_reasons=["inherited_parent"])
        S["records"].append(parent_row); S["states"].append(initial.tolist())
        S["preperturb"].append(initial.tolist()); S["perturbed"].append(initial.tolist())
        S["trace_bank"]["0"] = {"time": [0.], "state": [initial.tolist()], "diagnostics": []}

    def save(force=False):
        nonlocal last_checkpoint
        now = time.monotonic()
        if checkpoint_path is not None and (force or now-last_checkpoint >= p["checkpoint_interval_seconds"]):
            S["rng_state"] = copy.deepcopy(rng.bit_generator.state)
            prior = S["wall_seconds_prior"]
            S["wall_seconds_prior"] = prior + now-t0
            S["checkpoint_writes"] += 1
            _checkpoint(checkpoint_path, identity, S)
            S["wall_seconds_prior"] = prior
            last_checkpoint = now

    inherited_extinct = M.extinct(initial, p)
    if S["terminal_status"] is None and inherited_extinct:
        S.update(terminal_status="extinct", reason="inherited_extinct_parent")
    while S["terminal_status"] is None:
        if p["max_steps_per_call"] is not None and completed_this_call >= p["max_steps_per_call"]:
            S["reason"] = "execution_step_limit"; break
        if time.monotonic()-t0 >= p["max_wall_seconds"]:
            S["reason"] = "run_wall_time_limit"; break
        if S["active"] is None:
            same = len(S["records"]) == 1 and bool(parent_metadata.get("resume_same_pressure", False))
            before = initial.copy() if not S["records"] else np.asarray(S["states"][-1], dtype=float)
            previous_theta = start_theta if not S["records"] else S["records"][-1]["theta"]
            if not same and previous_theta >= p["theta_cap"]-1e-12:
                S.update(terminal_status="right_censored", reason="alive_at_theta_cap"); break
            theta = previous_theta if same else min(p["theta_cap"], round(previous_theta+p["theta_step"], 12))
            seeded = before.copy() if same else _perturb(before, rng, N, p["epsilon"])
            S["rng_state"] = copy.deepcopy(rng.bit_generator.state)
            S["active"] = _make_active(theta, before, seeded, S["rng_state"], same,
                                        float(parent_metadata.get("dwell", 0.)) if same else 0.)
        active = S["active"]
        interrupted = _relax(active, M, p,
            lambda: time.monotonic()-t0 >= p["max_wall_seconds"], lambda: save(False))
        if interrupted:
            S["reason"] = active["reason"]; break
        idx = len(S["records"]); row = _row(active, idx, idx-1)
        row.update(stage="same_pressure_extension" if active["no_new_perturbation"] else "exit_continuation",
                   inherited_parent=False)
        before = np.asarray(active["preperturb"]); after = np.asarray(active["y"])
        scale = np.r_[np.full(N, max(1., np.mean(abs(before[:N])))), np.full(N, 2.)]
        distance = float(np.sqrt(np.mean(((after-before)/scale)**2)))
        previous_status = S["records"][-1]["status"] if S["records"] else parent_metadata.get("start_status")
        event_reasons = []
        if idx == 1: event_reasons.append("first_continued_pressure")
        if previous_status == "homogeneous" and row["status"] == "pattern": event_reasons.append("pattern_entry")
        if distance > p["transition_relative_distance"]: event_reasons.append("large_state_change")
        if row["status"] in ["extinct", "failed", "unresolved"]: event_reasons.append(row["status"])
        row.update(state_change_rms=distance, event_candidate_reasons=event_reasons)
        S["records"].append(row); S["states"].append(active["y"])
        S["preperturb"].append(active["preperturb"]); S["perturbed"].append(active["perturbed_initial"])
        S["trace_bank"][str(idx)] = {"time": active["trace_time"], "state": active["trace_state"],
                                    "diagnostics": active["trace_diagnostics"]}
        if event_reasons: S["event_candidates"].append(idx)
        # Always protect the first and two most recent steps. The remaining
        # budget is the largest actual state-change events, not every plateau.
        protected = {0, 1, idx, max(0, idx-1)}
        ranked = sorted((int(k) for k in S["trace_bank"] if int(k) not in protected),
                        key=lambda i: (bool(S["records"][i]["event_candidate_reasons"]),
                                       S["records"][i]["state_change_rms"]), reverse=True)
        keep = protected | set(ranked[:max(0, p["max_trace_events"]-len(protected))])
        S["trace_bank"] = {k:v for k,v in S["trace_bank"].items() if int(k) in keep}
        S["active"] = None; completed_this_call += 1
        if row["status"] == "extinct": S.update(terminal_status="extinct", reason=row["reason"])
        elif row["status"] == "failed": S.update(terminal_status="integration_failure", reason=row["reason"])
        elif row["status"] == "unresolved": S.update(terminal_status="unresolved", reason=row["reason"])
        elif row["theta"] >= p["theta_cap"]-1e-12:
            S.update(terminal_status="right_censored", reason="alive_at_theta_cap")
        if len(S["records"]) % p["checkpoint_every_steps"] == 0: save(True)
    save(True)

    records = copy.deepcopy(S["records"]); states = list(S["states"])
    before = list(S["preperturb"]); perturbed = list(S["perturbed"])
    traces = copy.deepcopy(S["trace_bank"])
    if S["active"] is not None:
        a = S["active"]; idx = len(records)
        partial_row = _row(a, idx, idx-1, partial=True)
        partial_row.update(stage="same_pressure_extension" if a["no_new_perturbation"] else "exit_continuation",
                           inherited_parent=False)
        records.append(partial_row)
        states.append(a["y"]); before.append(a["preperturb"]); perturbed.append(a["perturbed_initial"])
        if len(traces) >= p["max_trace_events"]:
            removable = [int(k) for k in traces if int(k) not in {0, 1, idx-1}]
            if removable:
                victim = min(removable, key=lambda j: records[j].get("state_change_rms", 0.))
                del traces[str(victim)]
        traces[str(idx)] = {"time": a["trace_time"], "state": a["trace_state"],
                            "diagnostics": a["trace_diagnostics"]}
    indices = sorted(map(int, traces)); offsets = [0]; doffsets = [0]
    tt, yy, dd = [], [], []
    for i in indices:
        tr = traces[str(i)]; tt.extend(tr["time"]); yy.extend(tr["state"]); dd.extend(tr["diagnostics"])
        offsets.append(len(tt)); doffsets.append(len(dd))
    arrays = {
        "initial_state": initial.copy(), "theta": np.asarray([r["theta"] for r in records]),
        "states": np.asarray(states, dtype=float).reshape(-1, 2*N),
        "preperturb_state": np.asarray(before, dtype=float).reshape(-1, 2*N),
        "perturbed_initial": np.asarray(perturbed, dtype=float).reshape(-1, 2*N),
        "parent_index": np.asarray([r["parent_index"] for r in records], dtype=np.int32),
        "status": np.asarray([STATUS_CODE[r["status"]] for r in records], dtype=np.uint8),
        "trace_pressure_index": np.asarray(indices, dtype=np.int32),
        "trace_offsets": np.asarray(offsets, dtype=np.int32), "trace_time": np.asarray(tt),
        "trace_state": np.asarray(yy, dtype=float).reshape(-1, 2*N),
        "trace_diagnostic_offsets": np.asarray(doffsets, dtype=np.int32),
        "trace_diagnostics": np.asarray(dd, dtype=float).reshape(-1, 5),
    }
    last_alive = max((i for i,r in enumerate(records) if r["status"] in ["homogeneous", "pattern"]), default=None)
    last_pattern = max((i for i,r in enumerate(records) if r["status"] == "pattern"), default=None)
    parent_status = parent_metadata.get("start_status", "inherited_accepted_state")
    parent_accepted = not inherited_extinct and parent_status not in ["unresolved", "failed", "extinct"]
    last_alive_theta = records[last_alive]["theta"] if last_alive is not None else start_theta if parent_accepted else None
    first_extinct = next((i for i,r in enumerate(records) if r["status"] == "extinct"), None)
    bracket = ([last_alive_theta, records[first_extinct]["theta"]]
               if first_extinct is not None and last_alive_theta is not None else None)
    # A first-pressure unresolved state is not a measured living endpoint.
    status = S["terminal_status"] or "unresolved"
    metadata = {"schema": ENGINE_VERSION, "N": N, "Du": float(du), "Dv": float(dv),
        "seed": int(seed), "rng_bit_generator": "PCG64", "rng_initial_state": initial_rng,
        "rng_final_state": copy.deepcopy(rng.bit_generator.state),
        "rng_origin": "restored_parent_stream" if rng_state is not None else "explicit_new_seeded_stream",
        "parent_metadata": parent_metadata, "start_theta": start_theta,
        "initial_state_sha256": hashlib.sha256(initial.tobytes()).hexdigest(),
        "adjacency_float64_sha256": hashlib.sha256(M.A.tobytes()).hexdigest(),
        "model": {"population": "R*n**2-theta*n-Du*L@n", "resource": "2-R-R*n**2-Dv*L@R",
                  "supply_per_patch": 2, "resource_turnover": 1, "laplacian": "raw symmetric combinatorial"},
        "protocol": p, "status": status, "reason": S["reason"], "records": records,
        "theta_max_observed": last_alive_theta if status == "extinct" and bracket else None,
        "last_accepted_living_theta": last_alive_theta,
        "last_accepted_living_index": last_alive,
        "last_accepted_pattern_theta": records[last_pattern]["theta"] if last_pattern is not None else None,
        "last_accepted_pattern_index": last_pattern,
        "first_extinct_index": first_extinct, "endpoint_bracket": bracket,
        "finished_theta": records[-1]["theta"] if records else start_theta,
        "right_censored": status == "right_censored", "resumable": S["terminal_status"] is None,
        "inherited_extinct": inherited_extinct, "resume_count": S["resume_count"],
        "wall_seconds_this_call": time.monotonic()-t0,
        "wall_seconds": S["wall_seconds_prior"]+time.monotonic()-t0,
        "event_candidate_indices": S["event_candidates"],
        "retained_trace_indices": indices, "checkpoint_identity": identity,
        "status_codes": STATUS_CODE,
        "trace_diagnostic_fields": ["elapsed_time", "heterogeneity", "residual", "spectral_abscissa", "tail_range"],
        "endpoint_definition": "Last accepted living state followed by observed extinction under this inherited noisy pressure path; not a global existence boundary.",
        "classification": "No fold or Hopf classification is inferred from time integration or a state jump.",
        "noise_rule": "Relative<=epsilon, separately n/R-total-conserving, once per new pressure; no noise during same-pressure continuation.",
        "trace_retention": "Inherited parent, first new pressure and latest two steps plus the largest retained state-change events, bounded by max_trace_events; full states at all attempted pressures remain saved.",
    }
    return {"metadata": _plain(metadata), "arrays": arrays}
