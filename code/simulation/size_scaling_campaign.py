"""Scale-free size scaling of the end of tipping evasion.

Question: on scale-free dispersal networks, how does the last living mortality scale with network size N,
and is the exponent set by the degree exponent gamma through the largest hub's resource support?
Graphs: shifted-linear preferential attachment, P(attach to i) ~ k_i + a, m=2 new edges per node from K5;
gamma = 3 + a/m. Nested snapshots within each growth replicate. Per-patch input I=2 (h=1, theta_H=1), D_R=1,
fixed per-edge transport. The ODE engine and pressure protocol are copied unchanged from
ba_size_resource_budget_20261020 (per_patch arm) so that both cohorts share one scientific protocol.
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import argparse, json, time, traceback, hashlib, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy import sparse, linalg
from engine import Model, relax, spectral_check

ROOT = Path(__file__).resolve().parents[1]
M_EDGES = 2
OFFSETS = {-1.0: 'g2.5', 0.0: 'g3', 1.0: 'g3.5', 4.0: 'g5'}
SIZES = [16, 32, 64, 128, 256, 512, 1024, 2048]
PROTOCOL = dict(u_start=.2, u_step=.025, exit_width=.00125, epsilon=1e-5, rtol=2e-8, atol=2e-10, max_dwell=200000.)
BASE_SEED = 20261028

def dump(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)); tmp.replace(p)

def grow(a, seed, nmax):
    """Shifted-linear preferential attachment from K5; m=2 distinct targets with prob ~ (k_i + a)."""
    rng = np.random.default_rng(seed)
    deg = np.zeros(nmax); edges = [(i, j) for i in range(5) for j in range(i)]
    for i, j in edges: deg[i] += 1; deg[j] += 1
    for v in range(5, nmax):
        w = deg[:v] + a; w = w/w.sum()
        t = rng.choice(v, size=M_EDGES, replace=False, p=w)
        for x in sorted(int(z) for z in t): edges.append((v, x)); deg[v] += 1; deg[x] += 1
    return np.array(edges, dtype=np.int32)

def laplacian(edges, M):
    A = sparse.coo_matrix((np.ones(2*len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(M, M)).tocsr()
    return sparse.diags(np.asarray(A.sum(1)).ravel()) - A

def onset(ev, DN, h=1.0):   # identical to ba_size_resource_budget_20261020/code/campaign.py
    lam = ev[1:]; delta = DN/h; ok = delta*(2 + lam) < 1 - 1e-12
    if not np.any(ok):
        return dict(turing=False, u_T=None, theta_T=None, lambda_T=None, cutoff_DN=float(h/(2 + lam[0])), certificate='DN/h >= 1/(2+lambda2)')
    l = lam[ok]; lo = np.zeros(len(l)); hi = l/(l + 2)
    for _ in range(65):
        s = (lo + hi)/2; value = np.sqrt(1 - s*s)*(l - (l + 2)*s)/(l*((l + 2) - l*s))
        lo = np.where(value > delta, s, lo); hi = np.where(value > delta, hi, s)
    s = (lo + hi)/2; u = np.sqrt(1 - s*s); j = np.argmin(u)
    return dict(turing=True, u_T=float(u[j]), theta_T=float(h*u[j]), lambda_T=float(l[j]), cutoff_DN=float(h/(2 + lam[0])), certificate='strict mode crossing on high branch')

def capacities(ev, phi, D):
    P2 = phi**2; g = P2 @ (1/(1 + ev)); s = g**-0.5
    lo = np.full(len(s), 1e-9); hi = s + 1e-12
    for _ in range(200):
        mid = .5*(lo + hi); f = (P2/(mid[:, None] + D*ev[None, :])).sum(1) - 1/s
        lo = np.where(f > 0, mid, lo); hi = np.where(f > 0, hi, mid)
    return .5*(lo + hi), s

def prepare(plan):
    rows = []
    for item in plan:
        a, rep = item['a'], item['rep']; tag = OFFSETS[a]
        seed = BASE_SEED + 1009*rep + 7919*int(round(a + 2))
        all_edges = grow(a, seed, max(item['sizes']))
        for M in item['sizes']:
            p = ROOT/'networks'/f'{tag}_M{M:04d}_r{rep}.npz'
            if not p.exists():
                edges = all_edges[np.max(all_edges, axis=1) < M]
                L = laplacian(edges, M).toarray(); ev, phi = linalg.eigh(L); ev[abs(ev) < 1e-10] = 0
                np.savez_compressed(p, edges=edges, degree=np.diag(L), spectrum=ev, seed=seed, a=a, m=M_EDGES)
                cap = {}
                for D in sorted({.01, .03, .1} | set(item['DN'])):
                    k, s = capacities(ev, phi, D); c = int(np.argmax(k))
                    cap[str(D)] = dict(kappa_max=float(k.max()), core=c, core_degree=float(L[c, c]))
                dump(ROOT/'networks'/f'{tag}_M{M:04d}_r{rep}_capacity.json', dict(s_max=float(s.max()), k_max=float(np.diag(L).max()), capacity=cap))
            z = np.load(p); ev = z['spectrum']; deg = z['degree']
            capj = json.loads((ROOT/'networks'/f'{tag}_M{M:04d}_r{rep}_capacity.json').read_text())
            for dn in item['DN']:
                if M in item.get('skip', {}).get(str(dn), []): continue
                rows.append(dict(tag=tag, a=a, gamma=3 + a/M_EDGES, M=M, rep=rep, DN=dn, DR=1., theta_H=1., arm='per_patch',
                    mean_degree=float(deg.mean()), max_degree=float(deg.max()), lambda2=float(ev[1]), lambda_max=float(ev[-1]),
                    s_max=capj['s_max'], kappa_max=capj['capacity'].get(str(dn), {}).get('kappa_max'),
                    equilibrium_u_upper=float(capj['s_max']), seed=seed, **onset(ev, dn)))
    dump(ROOT/'cases.json', rows)
    return rows

def key(c):
    # Optional noise index for repeated perturbation histories on the same graph; absent/0 keeps the original key.
    base = f"{c['tag']}_M{c['M']:04d}_r{c['rep']}_DN{c['DN']:g}"
    return base + (f"_n{c['noise']}" if c.get('noise') else '')

def homogeneous(M, u):
    n = (1 + np.sqrt(1 - u*u))/u; return np.r_[np.full(M, n), np.full(M, u/n)]

def row(c, u, rr):
    y = rr['y']; M = c['M']; n = y[:M]; r = y[M:]
    return dict(u=float(u), theta=float(u), status=rr['status'], n_mean=float(n.mean()), n_max=float(n.max()),
        core=int(np.argmax(r*n*n)), high_count=int(np.count_nonzero(n > 1)),
        participation=float(n.sum()**2/np.dot(n, n)) if np.dot(n, n) > 0 else 0., r_mean=float(r.mean()),
        residual=float(rr.get('residual', 0)), dwell_tau=float(rr.get('tau_dwell', 0)), nfev=int(rr.get('nfev', 0)))

def one(c):
    """Same pressure continuation and exit refinement as the per_patch arm of the BA resource-budget study."""
    runkey = key(c); out = ROOT/'results'/runkey; out.mkdir(parents=True, exist_ok=True)
    if (out/'summary.json').exists(): return json.loads((out/'summary.json').read_text())
    z = np.load(ROOT/'networks'/f"{c['tag']}_M{c['M']:04d}_r{c['rep']}.npz"); L = laplacian(z['edges'], c['M'])
    model = Model(L, c['DN'], 1.0)
    rows = []; states = []; uvalues = []; checks = []; start = time.time()
    rng = np.random.default_rng(71001 + 10007*c['rep'] + 100003*int(round(c['a'] + 2)) + 1000003*int(c.get('noise', 0)))
    def save():
        dump(out/'curve.json', rows)
        dump(out/'progress.json', dict(case=c, points=len(rows), last=rows[-1] if rows else None, elapsed=time.time() - start))
    def append(u, rr, keep=False):
        rows.append(row(c, u, rr)); uvalues.append(float(u))
        if keep: states.append((float(u), rr['y'].copy()))
        save()
    def evolve(u, y): return relax(model, float(u), y, rng, **{k: PROTOCOL[k] for k in ['epsilon', 'rtol', 'atol', 'max_dwell']})
    end_status = 'unresolved'; lo = hi = None; last_live = None; last_u = None
    try:
        if not c['turing']:
            last_live = homogeneous(c['M'], .9999); last_u = .9999
            rr = evolve(1.00125, last_live); append(1.00125, rr)
            end_status = 'homogeneous_collapse' if rr['status'] == 'extinct' else 'no_turing_' + rr['status']
            lo, hi = (1., 1.00125) if rr['status'] == 'extinct' else (None, None)
        else:
            du = PROTOCOL['u_step']; u0 = min(PROTOCOL['u_start'], .75*c['u_T'])
            y = homogeneous(c['M'], u0); append(u0, dict(y=y, status='homogeneous')); last_live = y.copy(); last_u = u0
            umax = c['equilibrium_u_upper'] + .1
            grid = sorted(set(round(float(v), 10) for v in list(np.arange(u0 + du, umax + du/2, du)) + [1., 1.05, 1.1] if u0 < v <= umax))
            for u in grid:
                rr = evolve(u, y); append(u, rr)
                if rr['status'] == 'extinct': lo = last_u; hi = u; end_status = 'extinction_bracket'; break
                if rr['status'] not in ('pattern', 'homogeneous', 'stationary'): end_status = rr['status']; break
                y = rr['y']; last_live = y.copy(); last_u = u
            else: end_status = 'upper_bound_reached'
            if end_status == 'extinction_bracket':
                while end_status == 'extinction_bracket':
                    while hi - lo > PROTOCOL['exit_width'] + 1e-12:
                        mid = (lo + hi)/2; rr = evolve(mid, last_live); append(mid, rr)
                        if rr['status'] == 'extinct': hi = mid
                        elif rr['status'] in ('pattern', 'homogeneous', 'stationary'): lo = mid; last_u = mid; last_live = rr['y'].copy()
                        else: end_status = 'refinement_' + rr['status']; break
                    if end_status != 'extinction_bracket': break
                    rr = evolve(hi, last_live); append(hi, rr)
                    if rr['status'] == 'extinct': break
                    if rr['status'] not in ('pattern', 'homogeneous', 'stationary'): end_status = 'upper_recheck_' + rr['status']; break
                    lo = hi; last_u = hi; last_live = rr['y'].copy()
                    while hi < umax:
                        hi = min(hi + du, umax); rr = evolve(hi, last_live); append(hi, rr)
                        if rr['status'] == 'extinct': break
                        if rr['status'] not in ('pattern', 'homogeneous', 'stationary'): end_status = 'continued_' + rr['status']; break
                        lo = hi; last_u = hi; last_live = rr['y'].copy()
                    if hi >= umax and rr['status'] != 'extinct': end_status = 'upper_bound_reached'
        if last_live is not None:
            checks.append(dict(u=float(last_u), role='last_living', **spectral_check(model, last_live, last_u)))
            np.savez_compressed(out/'last_living.npz', u=last_u, state=last_live)
        dump(out/'spectral_checks.json', checks)
        n = last_live[:c['M']]; r = last_live[c['M']:]; q = r*n*n
        deg = np.asarray(L.diagonal()).ravel()
        s = dict(**c, run_key=runkey, end_status=end_status, exit_u_lo=lo, exit_u_hi=hi, last_u=last_u,
            endpoint_stability=checks[0].get('status', 'unchecked') if checks else 'unchecked',
            observed_postfold_pattern=any(z['status'] == 'pattern' and z['u'] > 1 for z in rows),
            terminal_core=int(np.argmax(q)), terminal_core_degree=float(deg[int(np.argmax(q))]),
            terminal_production_share=float(q.max()/q.sum()) if q.sum() > 0 else None,
            points=len(rows), elapsed_seconds=time.time() - start, protocol=PROTOCOL,
            maximum_residual=max((z['residual'] for z in rows if z['status'] in ('pattern', 'homogeneous', 'stationary')), default=0.))
        dump(out/'summary.json', s); return s
    except Exception:
        dump(out/'error.json', dict(traceback=traceback.format_exc(), case=c)); raise

def run(jobs, select=None):
    cases = json.loads((ROOT/'cases.json').read_text())
    if select: cases = [c for c in cases if all(c[k] == v for k, v in select.items())]
    cases.sort(key=lambda c: -c['M']*(1/c['DN'])**.5)   # longest first to avoid stragglers
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        fut = {pool.submit(one, c): c for c in cases}
        for f in as_completed(fut):
            c = fut[f]
            try: s = f.result(); print(json.dumps(dict(case=key(c), status=s['end_status'], lo=s['exit_u_lo'], hi=s['exit_u_hi'], kappa=c['kappa_max'], seconds=round(s['elapsed_seconds'], 1))), flush=True)
            except Exception as e: print(json.dumps(dict(case=key(c), error=repr(e))), flush=True)

PLAN = (
    [dict(a=0.0, rep=r, sizes=SIZES, DN=[.01, .03, .1], skip={'0.03': [2048], '0.1': [2048]} if r < 4 else {'0.01': [2048], '0.03': [2048], '0.1': [2048]}) for r in range(8)] +
    [dict(a=a, rep=r, sizes=SIZES[:-1], DN=[.01, .1]) for a in (-1.0, 1.0, 4.0) for r in range(5)])

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=['prepare', 'run', 'pilot', 'shard']); p.add_argument('--shard', type=int); p.add_argument('--nshards', type=int); p.add_argument('--jobs', type=int, default=14)
    a = p.parse_args()
    if a.command == 'prepare':
        rows = prepare(PLAN); print('cases', len(rows))
        dump(ROOT/'design.json', dict(question=__doc__, offsets=OFFSETS, m=M_EDGES, sizes=SIZES, plan=PLAN, protocol=PROTOCOL,
             engine_source='ba_size_resource_budget_20261020/code/engine.py (byte-identical copy)', base_seed=BASE_SEED))
    elif a.command == 'pilot':
        cases = json.loads((ROOT/'cases.json').read_text())
        c = next(x for x in cases if x['tag'] == 'g3' and x['M'] == 256 and x['rep'] == 0 and x['DN'] == .01)
        s = one(c); print(s['end_status'], s['exit_u_lo'], s['exit_u_hi'], 'kappa', c['kappa_max'], 'seconds', s['elapsed_seconds'])
    elif a.command == 'shard':
        # Independent single-process worker (the sandbox forbids multiprocessing semaphores).
        cases = json.loads((ROOT/'cases.json').read_text()); cases.sort(key=lambda c: -c['M']*(1/c['DN'])**.5)
        for i, c in enumerate(cases):
            if i % a.nshards != a.shard: continue
            try: s = one(c); print(json.dumps(dict(case=key(c), status=s['end_status'], lo=s['exit_u_lo'], hi=s['exit_u_hi'], kappa=c['kappa_max'], seconds=round(s['elapsed_seconds'], 1))), flush=True)
            except Exception as e: print(json.dumps(dict(case=key(c), error=repr(e))), flush=True)
    else: run(a.jobs)
