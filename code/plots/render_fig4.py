"""Figure 4: symmetry, heterogeneity and feasibility -- what network tipping evasion shares with a continuous medium and
what is new.  Panels (square_panels/Figure_4_{a..f}):
a  schematic (fig4_schematic.py): continuous gap/stripe/spot patterns; symmetric network, equivalent exits;
   heterogeneous network, inequivalent exits. Source b,c form Supplementary Figure S1; source d,e,f become main b,c,d.
b  symmetric network, ring C16 at D_N = 0.07.  Rows = pattern types (orbits under D16) met by the four archived forward
   histories, plus the single peak; bars = stable theta range of the type on C16 itself (full 32-D spectrum,
   code/derive/ring_c16_atlas.py -> data/derived/ring_c16_atlas_DN0.07.json); glyph = the 16-patch state.
c  heterogeneous network, five-node star at D_N = 0.07.  Rows = symmetry type of the equilibrium (leaf partition) with the
   order of its group values, which changes only at a state of higher symmetry, so it is constant along every stable
   segment (no occupancy threshold).  Hub family = hub the largest node.  Bars = stable segments of the exact atlas.
d, e  feasibility: the five-node star on either side of the reconnection D_A = 0.130808835 (D_N = 0.130, 0.131).  All
   stable branches in the (theta, N_hub) plane, the [1,1,3] saddle stretch that takes part in the collision, the
   deterministic forward route (grey band) with pattern glyphs and jump types; inset: the local window, exact branches.
f  where the best refuge is reachable: top, share of 2–16 archived star histories per slice (k = 4) ending at the hub against D_N
   with the entry switch D_x, the reconnection D_A and the capacity crossover D_C; bottom, the three thresholds for hub
   degree k = 3-8 (exact organizer and capacity continuation).
End markers (b-e), typed from the critical eigenvectors of the full Jacobian: circle fold (the critical vector keeps the
symmetry of the state), triangle branch point (it breaks it), diamond onset.  Node shading: one population scale.
Data: star_accessibility/interactive/{equilibria/equilibria_DN_{0.07,0.13,0.131}.json, HISTORY_INPUTS.json},
star_accessibility/derivations/bifurcation/{BRANCH_SCAN.csv, FOLD_PAIR.json}, ring5_vs_star_branches_20261030/results/
{ring16_0.07.json, organizer_continuation.json, exact_capacity_tracked.json}; data/derived/ring_c16_atlas_DN0.07.json."""
from package_paths import WORK, FIGURE_WORK
import collections, json, os, sys, subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clean_style as S
import render_fig2_panels as F2
import branch_helpers as R4
import fig4_schematic as SCH
import model
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.colors import LinearSegmentedColormap

PKG = Path(__file__).resolve().parents[2]
HERE = str(FIGURE_WORK); OUT = os.path.join(HERE, 'Figure_4', 'square_panels')
AN = os.path.join(HERE, '..', 'analysis', 'star_accessibility')
RING = str(WORK/'Computation/campaigns/ring5_vs_star_branches_20261030/results')
RING_ATLAS = PKG/'data'/'derived'/'ring_c16_atlas_DN0.07.json'
D0 = 0.07                                        # D_N of panels b, c
PW, PH = 3.4, 2.35                               # b, c
RW, RH = 3.4, 3.25                                # d, e
FW = 1.95                                        # f (height RH)
AXB = [.215, .165, .755, .80]
XL = (.86, 1.50)
RINGC = SCH.RINGC
POP = SCH.POP; NMAX = 2.6
DA, DC, DX = 0.130808835, 0.14868, 0.11351
NOTE_SIZE = 6.0

def note(ax, x, y, text, color=S.INK, ha='left', va='center', **kw):
    """Anchor labels in reserved whitespace, with a small opaque text margin."""
    return ax.text(x, y, text, fontsize=NOTE_SIZE, color=color, ha=ha, va=va,
                   bbox=dict(facecolor='white', edgecolor='none', pad=.5),
                   zorder=20, **kw)

def ensure(): os.makedirs(OUT, exist_ok=True)

# ---------- shared balloon helpers ----------
def marker(ax, x, y, kind, size=1.):
    if kind == 'fold': ax.scatter(x, y, s=12*size, marker='o', facecolor='white', edgecolor=S.INK, lw=.6, zorder=6)
    elif kind in ('branch', 'branch point'): ax.scatter(x, y, s=14*size, marker='^', color=S.INK, lw=0, zorder=6)
    else: ax.scatter(x, y, s=13*size, marker='D', facecolor='white', edgecolor=S.GRAY, lw=.6, zorder=6)

def route(ax, segs, col, off, label):
    for y, a, b in segs: ax.plot([a, b], [y + off]*2, color=col, lw=.95, zorder=5, solid_capstyle='butt')
    for (y0, _, b0), (y1, a1, _) in zip(segs[:-1], segs[1:]):
        ax.annotate('', (a1, y1 + off), (b0, y0 + off), arrowprops=dict(arrowstyle='-|>', lw=.6, color=col, mutation_scale=5, shrinkA=0, shrinkB=0), zorder=5)
    y, _, b = segs[-1]; ax.scatter(b, y + off, s=13, facecolor='white', edgecolor=col, lw=.85, zorder=7)
    if label:
        if b > 1.4:
            note(ax, b-.07, y+off+.48, label, color=col, ha='right')
        else:
            note(ax, b + .022, y + off, label, color=col)

def balloon_axes(nrows):
    F2.setup(); fig = plt.figure(figsize=(PW, PH)); ax = fig.add_axes(AXB)
    ax.set_xlim(*XL); ax.set_ylim(-nrows + .45, .6); ax.set_yticks(range(0, -nrows, -1)); ax.set_yticklabels([])
    ax.axvline(1, color=S.GRAY, lw=.5, ls=S.REFERENCE, zorder=0); ax.text(1.004, .5, r'$\theta_H$', fontsize=6, color=S.GRAY, va='top')
    S.ticks(ax, 'x', [.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5], ['0.9', '1.0', '1.1', '1.2', '1.3', '1.4', '1.5']); ax.set_xlabel(r'Mortality $\theta$')
    return fig, ax

def to_fig(fig, ax, x, y): return fig.transFigure.inverted().transform(ax.transData.transform((x, y)))

def legend_markers(ax, loc, branch_label, anchor=None):
    h1 = ax.scatter([], [], s=12, marker='o', facecolor='white', edgecolor=S.INK, lw=.6)
    h2 = ax.scatter([], [], s=14, marker='^', color=S.INK, lw=0); h3 = ax.scatter([], [], s=13, marker='D', facecolor='white', edgecolor=S.GRAY, lw=.6)
    kw = dict(bbox_to_anchor=anchor) if anchor else {}
    ax.legend([h3, h2, h1], ['onset', branch_label, 'fold'], fontsize=5.8, loc=loc, frameon=False, handletextpad=.4, borderaxespad=.45, labelspacing=.45, **kw)

def node_glyph(fig, x, y, pos, N, edges, w):
    a = fig.add_axes([x - w/2/fig.get_figwidth(), y - w/2/fig.get_figheight(), w/fig.get_figwidth(), w/fig.get_figheight()])
    a.set_xlim(-1.35, 1.35); a.set_ylim(-1.35, 1.35); a.axis('off'); a.set_aspect('equal')
    for i, j in edges: a.plot(*np.array([pos[i], pos[j]]).T, color=S.GRAY, lw=.35, zorder=1)
    n = np.clip(np.asarray(N, float), 0, NMAX)
    a.scatter(pos[:, 0], pos[:, 1], s=1.2 + 9*n/NMAX if len(N) > 5 else 3 + 14*n/NMAX, c=n, cmap=POP, vmin=0, vmax=NMAX,
              edgecolors=S.INK, linewidths=.3, zorder=2)

def onset_lambda(lam, D):
    def g(t):
        N = (1 + np.sqrt(1 - t*t))/t; return np.max(np.linalg.eigvals([[t - D*lam, N*N], [-2*t, -1 - N*N - lam]]).real)
    ts = np.arange(.3, 1, 1e-3); i = next((k for k, t in enumerate(ts) if g(t) > 0), None)
    if i is None: return np.nan
    lo, hi = ts[i - 1], ts[i]
    for _ in range(50):
        m = .5*(lo + hi); lo, hi = (lo, m) if g(m) > 0 else (m, hi)
    return hi

# ---------- a: schematic ----------
def panel_a():
    F2.setup(); fig = SCH.draw('a'); S.save(fig, OUT, 'Figure_4_a')

# ---------- b: symmetric network, ring C16 ----------
def panel_b():
    if not RING_ATLAS.exists():
        subprocess.run([sys.executable, str(PKG/'code'/'derive'/'ring_c16_atlas.py'), f'{D0:g}'], check=True)
    R = json.load(open(RING_ATLAS)); n = R['n']
    ang = np.pi/2 - 2*np.pi*np.arange(n)/n; pos = np.c_[np.cos(ang), np.sin(ang)]; edges = [(i, (i + 1) % n) for i in range(n)]
    rows = ['U'] + [r['type'] for r in R['route'] if r['type'] != 'U'] + [len(R['types']) - 1]
    Y = {r: -i for i, r in enumerate(rows)}
    fig, ax = balloon_axes(len(rows))
    tT = onset_lambda(4, D0)
    ax.plot([XL[0], tT], [Y['U']]*2, color=S.GRAY, lw=3.2, alpha=.35, solid_capstyle='butt', zorder=2); marker(ax, tT, Y['U'], 'onset')
    for r in rows[1:]:
        for s in R['types'][r]['stable']:
            ax.plot([s['lo'], s['hi']], [Y[r]]*2, color=RINGC, lw=3.2, alpha=.55 if r != rows[-1] else .25, solid_capstyle='butt', zorder=2)
            marker(ax, s['hi'], Y[r], s['upper'])
    segs = [(Y[q['type']], *q['theta']) for q in R['route']]; segs[0] = (segs[0][0], XL[0] + .005, segs[1][1] - .0025)
    route(ax, segs, RINGC, .17, '4/4')
    states = {q['type']: q['N'] for q in R['route'] if q['type'] != 'U'}
    states['U'] = [(1 + np.sqrt(1 - .95**2))/.95]*n; states[rows[-1]] = R['types'][rows[-1]]['stable'][0]['N_mid']
    for r in rows:
        X, Yf = to_fig(fig, ax, XL[0], Y[r]); node_glyph(fig, X - .16/PW, Yf, pos, states[r], edges, .2)
        fig.text(X - .3/PW, Yf, 'uniform' if r == 'U' else f"{R['types'][r]['peaks'][0]}", fontsize=5.4, ha='right', va='center', color=S.GRAY if r == 'U' else RINGC)
    fig.text(.012, .5, 'pattern on the ring (number of peaks)', rotation=90, fontsize=6, color=RINGC, va='center')
    ax.text(.985, .985, f'ring $C_{{16}}$, $D_N={D0:g}$', transform=ax.transAxes, fontsize=6.2, ha='right', va='top')
    legend_markers(ax, 'upper right', 'symmetry-breaking\nbranch point', anchor=(.98, .87))
    S.save(fig, OUT, 'Figure_4_b')

# ---------- c: heterogeneous network, star ----------
A5 = np.zeros((5, 5)); A5[0, 1:] = A5[1:, 0] = 1; L5 = model.laplacian(A5)
ROWS = ['U', 'h>4', 'h>3>1', 'h>2>2', 'h>1>3', '4>h', '3>h>1', '2>h>2', '1>h>3']
FAM = lambda r: 'U' if r == 'U' else ('H' if r.startswith('h') else 'L')

def groups(N, tol):
    lv = sorted(range(1, 5), key=lambda i: N[i]); g = [[lv[0]]]
    for i in lv[1:]:
        if abs(N[i] - N[g[-1][-1]]) <= tol*max(1, N[i]): g[-1].append(i)
        else: g.append([i])
    return g

def otype(N, tol=2e-3):
    N = np.asarray(N[:5])
    if np.ptp(N) < 5*tol*max(1, N.max()): return 'U'
    g = groups(N, tol); it = [('h', N[0])] + [(str(len(x)), np.mean(N[x])) for x in g]; it.sort(key=lambda t: -t[1])
    return '>'.join(k for k, _ in it)

def edge_type(x, theta, D, tol=2e-3):
    w, V = np.linalg.eig(model.jacobian(x, theta, D, L5)); o = np.argsort(-w.real); lead = w[o[0]].real
    vecs = [np.real(V[:5, i]) for i in o if abs(w[i].real - lead) < 1e-4]
    br = any(np.ptp(v[q]/np.max(abs(v))) > .05 for v in vecs for q in groups(x[:5], tol) if len(q) > 1)
    return 'branch' if br else 'fold'

def star_atlas(D):
    a = json.load(open(os.path.join(AN, 'interactive', 'equilibria', f'equilibria_DN_{D:.6f}.json'))); bars = []
    for b in a['branches']:
        if b['family'] in ('extinction', 'homogeneous_low'): continue
        P = sorted(b['points'], key=lambda p: p['theta']) if b['family'].startswith('homog') else b['points']; run = None
        for k, p in enumerate(P + [None]):
            c = ('U' if b['family'] == 'homogeneous_high' else otype(p['N'])) if p is not None and p['stable'] else None
            if run is not None and c != run[0]:
                k0 = run[3]; q = P[k0]; nx = P[k0 + 1] if k0 + 1 < len(P) and not P[k0 + 1]['stable'] else q
                kind = 'onset' if run[0] == 'U' else edge_type(np.r_[nx['N'], nx['R']], nx['theta'], D)
                bars.append((run[0], run[1], run[2], kind, P[(run[4] + k0)//2]['N'][:5])); run = None
            if c is not None:
                if run is None: run = [c, p['theta'], p['theta'], k, k]
                else: run[1] = min(run[1], p['theta']); run[2] = max(run[2], p['theta']); run[3] = k if p['theta'] >= run[2] else run[3]
    bars = sorted([b for b in bars if b[2] - b[1] > .004 and b[0] in ROWS], key=lambda b: (b[0], b[1])); out = []
    for b in bars:                                  # one interval per overlapping group; the marker of the segment ending last
        if out and out[-1][0] == b[0] and b[1] <= out[-1][2] + .003:
            o = out[-1]; out[-1] = (o[0], o[1], max(o[2], b[2]), b[3] if b[2] > o[2] else o[3], o[4] if o[2] - o[1] >= b[2] - b[1] else b[4])
        else: out.append(b)
    return out

def star_routes(D):
    H = json.load(open(os.path.join(AN, 'interactive', 'HISTORY_INPUTS.json'))); s = next(s for s in H['slices'] if abs(s['DN'] - D) < 1e-9)
    seqs = collections.Counter(); ex = {}
    for h in s['histories']:
        th = np.array(h['theta']); X = np.array(h['states']); last = h['last_equilibrium_index']; seq = []
        for t, x in zip(th[:last + 1], X[:last + 1]):
            if t < XL[0]: continue
            c = otype(x, 1e-2)
            if not seq or seq[-1][0] != c: seq.append([c, t, t, x[:5]])
            else: seq[-1][2] = t
            if abs(t - .5*(seq[-1][1] + seq[-1][2])) < .003: seq[-1][3] = x[:5]
        key = tuple(c for c, *_ in seq); seqs[key] += 1; ex.setdefault(key, seq)
    return seqs, ex, len(s['histories'])

def panel_c(D=D0):
    Y = {r: -i for i, r in enumerate(ROWS)}; COL = {'U': S.GRAY, 'H': S.HUB, 'L': S.LEAF}
    fig, ax = balloon_axes(len(ROWS)); atlas_state = {}
    for r, lo, hi, kind, Nm in star_atlas(D):
        ax.plot([max(lo, XL[0]), hi], [Y[r]]*2, color=COL[FAM(r)], lw=3.2, solid_capstyle='butt', alpha=.35 if r == 'U' else .55, zorder=2)
        marker(ax, hi, Y[r], kind)
        if r not in atlas_state or hi - lo > atlas_state[r][0]: atlas_state[r] = (hi - lo, Nm)
    seqs, ex, n = star_routes(D); glyph = {}; off = {S.HUB: [.17, .32], S.LEAF: [-.17, -.32]}
    total = collections.Counter(); done = set()
    for key, cnt in seqs.items(): total[key[-1]] += cnt
    for key, cnt in sorted(seqs.items(), key=lambda kv: -kv[1]):
        seq = ex[key]; col = COL[FAM(seq[-1][0])]
        route(ax, [(Y[c], a, b) for c, a, b, _ in seq], col, off[col].pop(0), '' if key[-1] in done else f'{total[key[-1]]}/{n}')
        done.add(key[-1])
        for c, a, b, x in seq:
            if c not in glyph or b - a > glyph[c][0]: glyph[c] = (b - a, x)
    for r in ROWS:
        if r not in glyph and r in atlas_state: glyph[r] = atlas_state[r]
        if r not in glyph: glyph[r] = (0, [0.6, 1.8, 1.8, 1.8, 1.8] if r == '4>h' else [1.5]*5)
    glyph['U'] = (0, [(1 + np.sqrt(1 - .95**2))/.95]*5)
    ax.axhline(Y['h>1>3'] - .5, color=S.LIGHT, lw=.5, zorder=0)
    pos = np.array([(0, 0), (-.85, .85), (.85, .85), (.85, -.85), (-.85, -.85)]); se = [(0, i) for i in range(1, 5)]
    lab = {'U': 'uniform', 'h>4': 'hub alone', '1>h>3': 'one leaf'}
    for r in ROWS:
        X, Yf = to_fig(fig, ax, XL[0], Y[r]); N = np.array(glyph[r][1])
        if r != 'U': N = np.r_[N[0], np.sort(N[1:])[::-1]]
        node_glyph(fig, X - .15/PW, Yf, pos, N, se, .19)
        if r in lab: fig.text(X - .3/PW, Yf, lab[r], fontsize=5.4, ha='right', va='center', color=COL[FAM(r)])
    yh = [to_fig(fig, ax, XL[0], Y[r])[1] for r in ('h>4', 'h>1>3')]; yl = [to_fig(fig, ax, XL[0], Y[r])[1] for r in ('4>h', '1>h>3')]
    fig.text(.012, np.mean(yh), 'hub largest', rotation=90, fontsize=6, color=S.HUB, va='center')
    fig.text(.012, np.mean(yl), 'a leaf group largest', rotation=90, fontsize=6, color=S.LEAF, va='center')
    ax.text(.985, .985, f'star, $D_N={D:g}$', transform=ax.transAxes, fontsize=6.2, ha='right', va='top')
    S.save(fig, OUT, 'Figure_4_c')

# ---------- d, e: feasibility, the reconnection on the star ----------
DNS = (0.130, 0.131)
HUB_ON = 1.0; PROJ_TOL = 4e-3; FULL_FAMILY = 'one_three'
RXL, RYL = (.935, 1.255), (0, 3.0)
ZX, ZY = (.9895, 1.0065), (.75, 1.85)
SHORT_JUMP = .15; SADDLE_N = (1.1, 1.6)
ROUTE_HALO = dict(color=S.INK, alpha=.26, lw=5.2, solid_capstyle='round', solid_joinstyle='round', zorder=1)

def draw_atlas(ax, atlas):
    for b in atlas['branches']:
        if b['family'] == 'extinction': continue
        P = sorted(b['points'], key=lambda p: p['theta']) if b['family'].startswith('homogeneous') else b['points']
        t = np.array([p['theta'] for p in P]); y = np.array([p['N'][0] for p in P]); st = np.array([bool(p['stable']) for p in P])
        top = np.array([p['N'][0] >= max(p['N'][1:5]) for p in P])     # hub the largest node: hub family (as panel c)
        if len(t) < 2: continue
        hom = b['family'].startswith('homogeneous')
        pts = np.c_[t, y]; dup = np.zeros(len(t), bool)
        for i in range(25, len(t)): dup[i] = np.min(np.hypot(*(pts[:i - 20] - pts[i]).T)) < PROJ_TOL
        seg = st[:-1] & st[1:]
        code = np.where(seg, np.where(hom, 3, np.where(top[:-1] & top[1:], 1, 2)), 0)
        cuts = np.r_[0, np.flatnonzero(np.diff(code) != 0) + 1, len(code)]
        for a, c in zip(cuts[:-1], cuts[1:]):
            k = code[a]; tt, yy = t[a:c + 1].copy(), y[a:c + 1].copy()
            if k == 0:
                if b['family'] != FULL_FAMILY: continue
                inwin = (tt >= ZX[0]) & (tt <= ZX[1]) & (yy >= SADDLE_N[0]) & (yy <= SADDLE_N[1])
                if not inwin.any(): continue
                near = (tt >= ZX[0] - .004) & (tt <= ZX[1] + .02) & (yy >= SADDLE_N[0] - .05) & (yy <= ZY[1] + .1)
                lab = np.cumsum(np.r_[1, np.diff(near.astype(int)) != 0]); keep = np.isin(lab, np.unique(lab[inwin & near]))
                tt = np.where(keep & near, tt, np.nan); tt[dup[a:c + 1]] = np.nan
                ax.plot(tt, yy, color='#5F686E', lw=.85, ls=S.UNSTABLE, zorder=2)
            else:
                ax.plot(tt, yy, color={1: S.HUB, 2: S.LEAF, 3: S.GRAY}[k], lw=1.15, zorder=3, solid_capstyle='butt')

def jump_type(x, theta, D):
    w, V = np.linalg.eig(model.jacobian(x, theta, D, L5)); k = np.argmin(abs(w))
    v = np.real(V[:5, k]); v /= np.abs(v).max(); N = x[:5]
    if np.ptp(N) < .02*N.max(): return 'onset'
    dev = max([np.ptp(v[g]) for g in groups(N, .02) if len(g) > 1] + [0])
    return 'fold' if dev < .05 else 'branch point'

def glyph(fig, ax, theta, nh, N, at, w=.2):
    X, Yf = to_fig(fig, ax, *at)
    g = fig.add_axes([X - w/2/fig.get_figwidth(), Yf - w/2/fig.get_figheight(), w/fig.get_figwidth(), w/fig.get_figheight()])
    g.set_xlim(-1.3, 1.3); g.set_ylim(-1.3, 1.3); g.axis('off')
    pos = np.array([(0, 0), (-.85, .85), (.85, .85), (.85, -.85), (-.85, -.85)])
    for i in range(1, 5): g.plot([0, pos[i][0]], [0, pos[i][1]], color=S.GRAY, lw=.4, zorder=1)
    n = np.clip(np.asarray(N, float), 0, NMAX)
    g.scatter(pos[:, 0], pos[:, 1], s=3 + 16*n/NMAX, c=n, cmap=POP, vmin=0, vmax=NMAX, edgecolors=S.INK, linewidths=.33, zorder=2)
    v = np.array(at) - (theta, nh); ax.plot([theta, theta + .6*v[0]], [nh, nh + .6*v[1]], color=S.LIGHT, lw=.45, zorder=1)

GLYPH_AT = {(0.130, 0): (.952, .62), (0.130, 1): (.958, 2.35), (0.130, 2): (1.0, 2.68), (0.130, 3): (1.06, 2.8), (0.130, 4): (1.13, 1.72),
            (0.131, 0): (.952, .62), (0.131, 1): (.958, 2.35), (0.131, 2): (1.028, 1.62), (0.131, 3): (1.095, .88), (0.131, 4): (1.16, .62)}
EVENT_LABELS = {
    (0.130, 'onset'): (.946, 1.04),
    (0.130, 'branch point'): (1.023, 1.44),
    (0.130, 'fold'): (1.014, 2.40),
    (0.131, 'onset'): (.946, 1.05),
    (0.131, 'branch point'): (1.047, 1.16),
    (0.131, 'fold'): (1.010, 1.87),
}
ZOOM_BOX = [.23, .095, .74, .16]

def route_star(fig, ax, h, D):
    th = np.array(h['theta']); X = np.array(h['states']); last = h['last_equilibrium_index']
    starts = [0] + [j['after_index'] for j in h['jumps']]; ends = [min(j['before_index'], last) for j in h['jumps']]
    for s0, e0 in zip(starts, ends): ax.plot(th[s0:e0 + 1], X[s0:e0 + 1, 0], **ROUTE_HALO)
    info = []
    for j in h['jumps']:
        a, b = j['before_index'], j['after_index']; kind = jump_type(X[a], th[a], D); info.append((th[a], X[a, 0], kind))
        if b > last: continue
        dy = X[b, 0] - X[a, 0]
        if abs(dy) < SHORT_JUMP:
            xs = th[a] + .008; sg = np.sign(dy) or 1.
            ax.annotate('', (xs, X[a, 0] + sg*.11), (xs, X[a, 0] - sg*.03), zorder=6, arrowprops=dict(arrowstyle='-|>', lw=.55, color=S.INK, mutation_scale=4.5, shrinkA=0, shrinkB=0))
        else:
            ax.annotate('', (th[b], X[b, 0]), (th[a], X[a, 0]), zorder=6, arrowprops=dict(arrowstyle='-|>', lw=.55, color=S.INK, mutation_scale=4.5, shrinkA=2, shrinkB=1.5))
    for (t, y, kind) in info: marker(ax, t, y, kind)
    seen = set()
    for (t, y, kind) in info[:-1]:
        if kind in seen: continue
        seen.add(kind); at=EVENT_LABELS[(D,kind)]
        color=S.GRAY if kind=='onset' else S.INK
        ax.annotate(kind, xy=(t,y), xytext=at, fontsize=NOTE_SIZE, color=color,
                    ha='left', va='center', zorder=20,
                    bbox=dict(facecolor='white',edgecolor='none',pad=.5),
                    arrowprops=dict(arrowstyle='-',lw=.45,color=S.GRAY,shrinkA=2,shrinkB=4))
    dy = -.17 if X[last, 0] > .4 else .17
    note(ax, th[last] - .005, X[last, 0] + dy, 'fold, extinct', ha='right')
    for k, (s0, e0) in enumerate(zip(starts, ends)):
        m = (s0 + e0)//2 if k else int(np.argmin(abs(th[:e0 + 1] - .958)))
        glyph(fig, ax, th[m], X[m, 0], X[m, :5], GLYPH_AT.get((D, k), (th[m], X[m, 0] + .4)))
    return th[last]

def refuge(ax, atlas, end_route):
    b = [b for b in atlas['branches'] if b['family'] == 'synchronous_leaves']
    pts = [(p['theta'], p['N'][0]) for x in b for p in x['points'] if p['stable'] and p['N'][0] > HUB_ON]
    tF, nF = max(pts); marker(ax, tF, nF, 'fold')
    note(ax, 1.10, 2.56, 'stable hub refuge', color=S.HUB, ha='center', va='bottom')
    y = .6; nE = .12
    ax.annotate('', (tF, y), (end_route, y), arrowprops=dict(arrowstyle='<->', lw=.5, color=S.HUB, shrinkA=0, shrinkB=0, mutation_scale=4))
    ax.plot([tF, tF], [y, nF], color=S.HUB, lw=.4, ls=(0, (1, 1.5)), zorder=1)
    ax.plot([end_route, end_route], [nE + .05, y], color=S.HUB, lw=.4, ls=(0, (1, 1.5)), zorder=1)
    note(ax, .5*(tF + end_route), y + .08, rf'$\Delta\theta={tF - end_route:.3f}$', color=S.HUB, ha='center', va='bottom')

def zoom(ax, D, h):
    scan = np.genfromtxt(os.path.join(R4.BF, 'BRANCH_SCAN.csv'), delimiter=',', names=True)
    R4.draw_branches(ax, scan, D)
    th = np.array(h['theta']); X = np.array(h['states']); last = h['last_equilibrium_index']
    m = (th >= ZX[0]) & (th <= ZX[1]) & (np.arange(len(th)) <= last)
    ax.scatter(th[m], X[m, 0], s=3, facecolor='white', edgecolor=S.INK, lw=.35, zorder=5)
    for j in h['jumps']:
        a, b = j['before_index'], j['after_index']
        if ZX[0] <= th[a] <= ZX[1]:
            marker(ax, th[a], X[a, 0], jump_type(X[a], th[a], D), 1.2)
            ax.annotate('', (th[b], X[b, 0]), (th[a], X[a, 0]), arrowprops=dict(arrowstyle='-|>', lw=.6, color=S.INK, mutation_scale=5, shrinkA=3, shrinkB=2), zorder=7)
            note(ax, 1.001, 1.28, 'fold, jump')
    if D <= DA:
        note(ax, .9905, 1.22, 'saddle', color=S.GRAY)
        note(ax, .995, 1.88, 'route passes', color=S.HUB)
    ax.set_xlim(*ZX); ax.set_ylim(ZY[0], 2.12)
    S.ticks(ax, 'x', [.99, 1.0], ['0.99', '1.00']); S.ticks(ax, 'y', [.8, 1.2, 1.6], ['0.8', '1.2', '1.6'])
    ax.tick_params(labelsize=5.8, length=1.8, pad=1.5); ax.patch.set_facecolor('white'); ax.set_zorder(10)

def panel_route(D, letter):
    H = json.load(open(os.path.join(AN, 'interactive', 'HISTORY_INPUTS.json')))
    F2.setup(); fig = plt.figure(figsize=(RW, RH)); ax = fig.add_axes([.23, .36, .74, .62])
    atlas = json.load(open(os.path.join(AN, 'interactive', 'equilibria', f'equilibria_DN_{D:.6f}.json')))
    h = next(s for s in H['slices'] if abs(s['DN'] - D) < 1e-9)['histories'][0]
    ax.set_xlim(*RXL); ax.set_ylim(*RYL)
    draw_atlas(ax, atlas); end = route_star(fig, ax, h, D)
    az = fig.add_axes(ZOOM_BOX); zoom(az, D, h)
    az.set_xlabel(r'Mortality $\theta$', fontsize=6, labelpad=1)
    az.set_ylabel(r'Population density $N_h$', fontsize=6, labelpad=2)
    if D > DA: refuge(ax, atlas, end)
    ax.axvline(1, color=S.GRAY, lw=.5, ls=S.REFERENCE, zorder=0); ax.text(.997, .03, r'$\theta_H$', fontsize=6, color=S.GRAY, va='bottom', ha='right')
    S.ticks(ax, 'x', [.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25], ['', '1.0', '', '1.1', '', '1.2', '']); S.ticks(ax, 'y', [0, 1, 2], ['0', '1', '2'])
    ax.set_ylabel(r'Population density $N_h$', labelpad=2)
    ax.set_xlabel(r'Mortality $\theta$', labelpad=1)
    cut = D > DA
    ax.text(.975, .975, f'$D_N={D:.3f}{">" if cut else "<"}D_A$\n' + ('route bypasses\nthe hub refuge' if cut else 'route reaches\nthe hub refuge'),
            transform=ax.transAxes, fontsize=5.9, ha='right', va='top', linespacing=1.15)
    ax.add_patch(Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec=S.GRAY, lw=.45, zorder=9))
    connector = ConnectionPatch(xyA=(ZX[0], ZY[0]), coordsA=ax.transData,
                                xyB=(0.02, 1), coordsB=az.transAxes,
                                arrowstyle='-', lw=.55, color=S.GRAY,
                                connectionstyle='angle,angleA=180,angleB=90,rad=5',
                                clip_on=False, zorder=0)
    fig.add_artist(connector)
    S.save(fig, OUT, f'Figure_4_{letter}')

# ---------- f: where the best refuge is reachable ----------
def panel_f():
    H = json.load(open(os.path.join(AN, 'interactive', 'HISTORY_INPUTS.json'))); x, y = [], []
    for s in H['slices']:
        f = [h['final_core_type'] for h in s['histories']]
        if s['DN'] > .25 or len(f) < 2: continue
        x.append(s['DN']); y.append(sum(v == 'hub' for v in f)/len(f))
    F2.setup(); fig = plt.figure(figsize=(FW, 3.8))
    a1 = fig.add_axes([.24, .6, .71, .33]); a2 = fig.add_axes([.24, .125, .71, .33])
    for lo, hi, col in ((0, DX, '#F1EEF4'), (DA, DC, '#F6E3E6')): a1.axvspan(lo, hi, color=col, lw=0, zorder=0)
    a1.plot(x, y, color=S.HUB, lw=.8, zorder=2); a1.scatter(x, y, s=8, facecolor='white', edgecolor=S.HUB, lw=.6, zorder=3)
    for v, lab, dx in ((DX, r'$D_\times$', -.009), (DA, r'$D_A$', .001), (DC, r'$D_C$', .009)):
        a1.axvline(v, color=S.INK, lw=.45, ls=':', zorder=1); a1.text(v + dx, 1.12, lab, fontsize=5.6, ha='center', va='bottom')
    a1.text(.056, .78, 'onset\nmode', fontsize=5., ha='center', va='center', linespacing=1.)
    a1.text(.1395, .45, 'cut', fontsize=5., ha='center', va='center', rotation=90, color=S.LEAF)
    a1.text(.205, .3, 'leaf\nbest', fontsize=5., ha='center', va='center', color=S.LEAF, linespacing=1.)
    a1.set_xlim(0, .25); a1.set_ylim(-.08, 1.08); S.ticks(a1, 'y', [0, .5, 1], ['0', '0.5', '1']); S.ticks(a1, 'x', [0, .1, .2], ['0', '0.1', '0.2'])
    a1.set_ylabel('Hub selection\nfrequency', linespacing=1.05, labelpad=1); a1.set_xlabel(r'$D_N$ (star, $k=4$)', labelpad=1)
    O = json.load(open(f'{RING}/organizer_continuation.json')); C = json.load(open(f'{RING}/exact_capacity_tracked.json'))
    ks = np.arange(3, 9); Da = np.array([O[str(k)]['d'] for k in ks]); Dc = np.array([C[str(k)]['D_C_interp'] for k in ks])
    def cross(k):
        lo, hi = .005, 1/(k + 3) - 1e-4; f = lambda D: onset_lambda(1, D) - onset_lambda(k + 1, D)
        for _ in range(40):
            m = .5*(lo + hi); lo, hi = (m, hi) if f(lo)*f(m) > 0 else (lo, m)
        return hi
    Dx = np.array([cross(k) for k in ks])
    a2.fill_between(ks, Da, Dc, color='#F6E3E6', lw=0, zorder=0)
    a2.plot(ks, Dc, color=S.HUB, lw=.9, marker='o', ms=2.4, mfc='white', zorder=3); a2.plot(ks, Da, color=S.LEAF, lw=.9, marker='o', ms=2.4, mfc='white', zorder=3)
    a2.plot(ks, Dx, color=S.GRAY, lw=.8, ls=S.GUIDE, marker='o', ms=2., mfc='white', zorder=3)
    a2.text(8.15, Dc[-1], r'$D_C$', fontsize=5.6, color=S.HUB, va='center'); a2.text(8.15, Da[-1], r'$D_A$', fontsize=5.6, color=S.LEAF, va='center')
    a2.text(8.15, Dx[-1], r'$D_\times$', fontsize=5.6, color=S.GRAY, va='center')
    a2.text(5.4, .5*(Da[2] + Dc[2]) - .0008, 'threshold\nseparation', fontsize=4.9, ha='center', va='center', color=S.LEAF, linespacing=1.)
    a2.set_xlim(2.7, 8.9); a2.set_ylim(.055, .165); S.ticks(a2, 'x', list(ks)); S.ticks(a2, 'y', [.08, .12, .16], ['0.08', '0.12', '0.16'])
    a2.set_xlabel('Hub degree $k$', labelpad=1); a2.set_ylabel(r'Population dispersal $D_N$', labelpad=2)
    S.save(fig, OUT, 'Figure_4_f')

def panel_degree():
    """Preserve the original degree plot exactly, cropped from its vector PDF."""
    import pymupdf as fitz
    src=fitz.open(PKG/'data/derived/figure4_layout/original_thresholds_and_selection.pdf')
    rect=src[0].rect
    clip=fitz.Rect(0,rect.height/2,rect.width,rect.height)
    doc=fitz.open();page=doc.new_page(width=clip.width,height=clip.height)
    page.show_pdf_page(page.rect,src,0,clip=clip)
    stem=Path(OUT)/'Figure_4_degree'
    doc.save(str(stem)+'.pdf');page.get_pixmap(dpi=300).save(str(stem)+'.png')
    Path(str(stem)+'.svg').write_text(page.get_svg_image(text_as_path=False))
    doc.close();src.close()

def panel_probability():
    """Observed selection estimates with small-sample uncertainty, not a fitted curve."""
    rows=json.load(open(PKG/'data/derived/figure4_layout/selection_probability.json'))['rows']
    x=np.array([r['DN'] for r in rows]);p=np.array([r['probability'] for r in rows])
    ci=np.array([r['wilson95'] for r in rows])
    F2.setup();fig=plt.figure(figsize=(1.6,1.22));ax=fig.add_axes([.30,.26,.66,.59])
    ax.axvspan(DA,DC,color='#F6E3E6',lw=0,zorder=0)
    ax.plot([0,DX],[.5,.5],color=S.GRAY,lw=.7,ls=S.UNSTABLE,zorder=1)
    ax.errorbar(x,p,yerr=np.maximum(np.array([p-ci[:,0],ci[:,1]-p]),0),fmt='o',
                color=S.HUB,mfc='white',ms=2.3,mew=.55,ecolor='#B4A5C0',elinewidth=.45,capsize=1,zorder=3)
    for v,lab,tx in [(DX,r'$D_\times$',.092),(DA,r'$D_A$',.133),(DC,r'$D_C$',.177)]:
        ax.axvline(v,color=S.GRAY,lw=.4,ls=':',zorder=1)
        ax.annotate(lab,xy=(v,1.03),xytext=(tx,1.15),fontsize=5.8,ha='center',va='bottom',
                    arrowprops=dict(arrowstyle='-',color=S.GRAY,lw=.35),annotation_clip=False)
    ax.set(xlim=(0,.25),ylim=(-.06,1.06))
    S.ticks(ax,'x',[0,.1,.2],['0','0.1','0.2']);S.ticks(ax,'y',[0,.5,1],['0','0.5','1'])
    ax.set_xlabel(r'$D_N$',fontsize=6,labelpad=1)
    ax.set_ylabel(r'$P_{\mathrm{hub}}$',fontsize=7,labelpad=2)
    ax.tick_params(labelsize=5.8,length=1.6,pad=1.2)
    S.save(fig,OUT,'Figure_4_probability')

if __name__ == '__main__':
    ensure(); panel_a(); panel_b(); panel_c(); panel_route(0.130, 'd'); panel_route(0.131, 'e'); panel_f(); panel_degree(); panel_probability()
