"""C16 ring at a given D_N (default 0.1; I = 2, D_R = 1): stable intervals and instability types of the pattern types used by Figure 4a.
Pattern type = orbit of the state under the dihedral group D16 (isotropy subgroup Sigma, rotations and reflections that fix N).
Sources: the four archived forward histories ring16_0.1.json (one representative state per visited type) and the regular
site-centred types with 8, 4, 2 and 1 peaks (L = 2, 4, 8, 16).  Each state is continued in theta on C16 itself (Newton,
step 0.0025, both directions; stop when Newton fails, Sigma or the peak layout changes, or N jumps by > 0.15 in one step); stability from the full 32 x 32 Jacobian.
Type of the upper stability edge, from the critical eigenvectors (all eigenvalues within 1e-6 of the leading one):
  fold          the critical vector stays inside Fix(Sigma)
  branch point  the critical vector breaks Sigma (symmetry-breaking)
Edges are refined by continuing upward with a halving step down to 2e-6 (see refine).
Each history jump takes the type of the refined stability edge of the state it leaves.
Input: archived ring16_<D_N>.json (ring5_vs_star_branches_20261030/results), read through code/data_access.py.
Output: data/derived/ring_c16_atlas_DN<D_N>.json (used by code/plots/render_fig4.py, panel b).
Run from the package root:  env/py code/derive/ring_c16_atlas.py [D_N]"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
PKG = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(PKG/'code'))
import model, tempfile
from data_access import Archive
HERE = PKG/'data'/'derived'
n, D = 16, float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
REL = f'Computation/campaigns/ring5_vs_star_branches_20261030/results/ring16_{D:g}.json'
SRC = Path(tempfile.mkdtemp())/'ring16.json'; Archive().extract(REL, SRC)
A = np.zeros((n, n))
for i in range(n): A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1
LAP = model.laplacian(A)
F = lambda x, th: model.rhs(x, th, D, LAP); J = lambda x, th: model.jacobian(x, th, D, LAP)
G = [(r, s) for r in range(n) for s in (1, -1)]                       # i -> s*i + r
def act(g, v): r, s = g; idx = (s*np.arange(n) + r) % n; w = np.empty_like(v); w[idx] = v; return w
def isotropy(N, tol=1e-5): return [g for g in G if np.max(abs(act(g, N) - N)) < tol*max(1, N.max())]
def sig_key(S): return tuple(sorted(S))
def newton(x, th):
    for _ in range(50):
        f = F(x, th)
        if np.max(abs(f)) < 1e-11: return x
        x = x - np.linalg.solve(J(x, th), f)
    return None
def symmetrize(x, S):                                                   # project onto Fix(Sigma) to remove noise
    N, R = x[:n], x[n:]; return np.r_[np.mean([act(g, N) for g in S], 0), np.mean([act(g, R) for g in S], 0)]
def crit(x, th, tol=1e-6):
    w, V = np.linalg.eig(J(x, th)); o = np.argsort(-w.real); lead = w[o[0]].real
    k = [i for i in o if abs(w[i].real - lead) < tol*max(1, abs(lead)) + 1e-9]
    return lead, [np.real(V[:, i]) for i in k] + [np.imag(V[:, i]) for i in k if np.max(abs(np.imag(V[:, i]))) > 1e-9]
def breaks(vecs, S):
    for v in vecs:
        v = v/np.max(abs(v))
        for g in S:
            if np.max(abs(np.r_[act(g, v[:n]), act(g, v[n:])] - v)) > 1e-4: return True
    return False
def describe(N):
    hi = np.flatnonzero(N > .5*(N.max() + N.min())); gaps = tuple(int(d) for d in np.diff(np.r_[hi, hi[0] + n])) if len(hi) else ()
    return len(hi), gaps
def refine(N, th, S):
    """Continue upward from a stable state with a halving step (down to 2e-6) to its stability edge, and type the edge:
    the eigenvector closest to crossing at the edge breaks Sigma -> branch point (and which elements of Sigma it
    reverses: a rotation = some peaks die, a reflection = peaks shift); otherwise -> fold.  For far-apart peaks the
    in-phase (fold) and anti-phase (one peak dies) modes are nearly degenerate; the one that crosses first decides."""
    x = newton(np.r_[N, model.equilibrium_resources(N, LAP)], th); step = .0025; lost = False
    while step > 2e-6:
        z = newton(x, th + step)
        ok = z is not None and sig_key(isotropy(z[:n])) == sig_key(S) and np.max(abs(z[:n] - x[:n])) < .15*step/.0025 + 1e-3 and describe(z[:n]) == describe(x[:n])
        if ok and crit(z, th + step)[0] < 0: x, th = z, th + step
        else: lost = ok; step /= 2
    lead, vecs = crit(x, th); br = breaks(vecs, S)
    rev = sorted({('rotation' if g[1] == 1 else 'reflection') for g in S for v in vecs
                  if np.max(abs(np.r_[act(g, v[:n]), act(g, v[n:])] + v))/np.max(abs(v)) < 1e-4})
    return float(th), ('branch point' if br else 'fold'), rev
def continue_type(x0, th0):
    x0 = newton(x0, th0); S0 = sig_key(isotropy(x0[:n])); pts = []
    for sgn in (1, -1):
        x, th = x0.copy(), th0
        while .7 < th < 1.6:
            lead, vecs = crit(x, th); pts.append(dict(theta=th, N=x[:n].tolist(), lead=lead, breaks=breaks(vecs, list(S0))))
            th = round(th + sgn*.0025, 6); z = newton(x, th)
            if z is None or sig_key(isotropy(z[:n])) != S0 or np.ptp(z[:n]) < 1e-3 or np.max(abs(z[:n] - x[:n])) > .15 or describe(z[:n]) != describe(x[:n]): break
            x = symmetrize(z, list(S0))
    pts.sort(key=lambda p: p['theta']); st = [p for p in pts if p['lead'] < -1e-9]
    out = dict(sigma_order=len(S0), exist=[pts[0]['theta'], pts[-1]['theta']], peaks=describe(np.array(x0[:n])))
    if st:
        runs, cur = [], [st[0]]                                             # stable runs (contiguous in theta)
        for p in st[1:]:
            if p['theta'] - cur[-1]['theta'] < .0026: cur.append(p)
            else: runs.append(cur); cur = [p]
        runs.append(cur); out['stable'] = []
        for r in runs:
            m = r[len(r)//2]; edge, kind, broken = refine(np.array(m['N']), m['theta'], list(S0))
            out['stable'].append(dict(lo=r[0]['theta'], hi=edge, upper=kind, broken=broken, N_mid=m['N']))
    return out
def regular(L, th=1.1):
    N = np.where(np.arange(n) % L == 0, 2.2, .05); R = np.where(N > 1, .45, 1.5); x = np.r_[N, R]
    return solve_ivp(lambda t, y: F(y, th), (0, 3000), x, method='LSODA', rtol=1e-9, atol=1e-11).y[:, -1], th
P = json.load(open(SRC))['histories']
res = dict(DN=D, n=n, types=[], route=[])
h = P[0]; th = np.array([p[0] for p in h]); X = np.array([p[1] for p in h])
prev = None; seq = []
for i, x in enumerate(X):
    k = 'U' if np.ptp(x[:n]) < .05 else (describe(x[:n]), sig_key(isotropy(x[:n], 1e-3)))
    if k != prev: seq.append([k, i, i]); prev = k
    else: seq[-1][2] = i
for k, a, b in seq:
    if k == 'U': res['route'].append(dict(type='U', theta=[float(th[a]), float(th[b])])); continue
    m = (a + b)//2; t = continue_type(X[m].copy(), float(th[m])); t['source'] = 'history'
    edge = min(t['stable'], key=lambda q: abs(q['hi'] - th[b])); jump = edge['upper']; lead = crit(X[b], th[b])[0]
    res['types'].append(t); res['route'].append(dict(type=len(res['types']) - 1, theta=[float(th[a]), float(th[b])], jump_after=jump,
                                                    lead_before_jump=float(lead), N=X[m][:n].tolist()))
    print('route', t['peaks'], f"{th[a]:.4f}-{th[b]:.4f}", 'stable', [(s['lo'], s['hi'], s['upper']) for s in t.get('stable', [])], 'jump', jump, f'lead {lead:.3f}')
lead, vecs = crit(X[0], th[0])
for L in (2, 4, 8, 16):
    x, t0 = regular(L); t = continue_type(x, t0); t['source'] = f'regular L={L}'; res['types'].append(t)
    print('regular', L, t['peaks'], 'stable', [(s['lo'], s['hi'], s['upper']) for s in t.get('stable', [])])
res['source'] = REL; json.dump(res, open(HERE/f'ring_c16_atlas_DN{D:g}.json', 'w'))
