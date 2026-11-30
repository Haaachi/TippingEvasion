"""Figure 2 size panels: onset theta_T and end theta_end versus network size N for one BA growth sequence (gamma = 3,
replicate r0) and one open-boundary square lattice, at D_N = 0.01, 0.1, 0.3. One history per network size and D_N.
Markers: observed (onset = midpoint of the first patterned pressure bracket; end = last living mortality).
Lines: theory (spectral onset theta_T; single-core capacity kappa_max). Separate square files, no background shading.
Data: Computation/campaigns/scale_free_size_scaling_20261028/{cases.json, cases_ext.json, results/}."""
from package_paths import WORK, FIGURE_WORK
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clean_style as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = str(FIGURE_WORK)
CAMP = str(WORK / 'Computation/campaigns/scale_free_size_scaling_20261028')
OUT = os.path.join(HERE, 'Figure_2', 'square_panels')
W, H = 1.98, 1.92; AX = [0.43/W, 0.36/H, 1.45/W, 1.45/H]
NET = {'g3': dict(label='BA', marker='o', ls='-'), 'olat': dict(label='Lattice', marker='s', ls=(0, (3, 1.6)))}
DNS = [0.0, 0.01, 0.1]
# Network hue as in panels a-d (BA blue, open lattice brown); stronger population dispersal = darker shade.
DNC_NET = {'g3': {0.0: '#8EC0E3', 0.01: '#3C8DC6', 0.1: '#0B4F80'}, 'olat': {0.0: '#D9BE96', 0.01: '#A9824F', 0.1: '#5E4424'}}   # 3-step blue ramp (OKLab L .71/.56/.41)
NMAX = 1024

def setup():
    S.apply()
    import matplotlib as mpl
    mpl.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
                         'legend.fontsize': 6, 'axes.labelpad': 2, 'xtick.major.size': 2.3, 'ytick.major.size': 2.3})

def key(c): return f"{c['tag']}_M{c['M']:04d}_r{c['rep']}_DN{c['DN']:g}"

def load():
    """One graph per network type; per (N, D_N) the base history plus repeat-noise histories (cases_noise.json).
    Returns per-history rows; draw() averages them."""
    cases = json.load(open(f'{CAMP}/cases.json')) + json.load(open(f'{CAMP}/cases_ext.json')) + json.load(open(f'{CAMP}/cases_noise.json'))
    rows = []; seen = set()
    for c in cases:
        if c['rep'] != 0 or c['tag'] not in NET or c['DN'] not in DNS or c['M'] > NMAX: continue
        k = key(c) + (f"_n{c['noise']}" if c.get('noise') else '')
        if k in seen: continue
        seen.add(k); p = f"{CAMP}/results/{k}"
        if not os.path.exists(p + '/summary.json'): continue
        s = json.load(open(p + '/summary.json')); curve = json.load(open(p + '/curve.json'))
        if s.get('endpoint_stability') != 'stable': continue
        ok_end = s['end_status'] == 'extinction_bracket'
        us = [r['u'] for r in curve]; st = [r['status'] for r in curve]
        i = next((j for j, x in enumerate(st) if x == 'pattern'), None)
        onset = .5*(us[i - 1] + us[i]) if i else np.nan
        rows.append(dict(tag=c['tag'], N=c['M'], DN=c['DN'], noise=c.get('noise', 0), theta_T=c['u_T'], onset=onset,
                         end=s['exit_u_lo'] if ok_end else np.nan, kappa=c['kappa_max']))
    return rows

LABEL_AT = {  # (which, DN): (N, y factor/offset, text side) for the on-curve D_N labels, placed on the BA curve
    ('end', .0): (150, 1.3), ('end', .01): (34, 1.24), ('end', .03): (300, .77), ('end', .1): (520, 1.16),
    ('onset', .0): (300, -.06),
    ('onset', .01): (40, -.05), ('onset', .03): (40, -.045), ('onset', .1): (40, -.045)}

def draw(rows, which, name):
    """Observed values only: onset = first patterned bracket midpoint; end = last living mortality."""
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes(AX)
    for tag, st in NET.items():
        for DN in DNS:
            fld = 'onset' if which == 'onset' else 'end'; col = DNC_NET[tag][DN]
            Ns = sorted({r['N'] for r in rows if r['tag'] == tag and r['DN'] == DN})
            vals = [np.array([r[fld] for r in rows if r['tag'] == tag and r['DN'] == DN and r['N'] == n and np.isfinite(r[fld])]) for n in Ns]
            N = np.array([n for n, v in zip(Ns, vals) if len(v)]); vals = [v for v in vals if len(v)]
            y = np.array([v.mean() for v in vals])
            for n, v in zip(N, vals):                     # spread over repeat-noise histories
                if len(v) > 1 and np.ptp(v) > 0: ax.plot([n, n], [v.min(), v.max()], color=col, lw=.6, zorder=2, solid_capstyle='butt')
            ax.plot(N, y, color=col, lw=.9, ls=st['ls'], zorder=2)
            ax.scatter(N, y, s=12 if tag == 'g3' else 10, marker=st['marker'], facecolor='white', edgecolor=col, lw=.75, zorder=3)
            if tag == 'g3':
                n0, f = LABEL_AT[(which, DN)]; y0 = np.interp(np.log(n0), np.log(N), y)
                lab = f'$D_N={DN:g}$'
                ax.text(n0, y0*f if which == 'end' else y0 + f, lab, fontsize=5.6, color=col, ha='center', va='center')
    ax.set_xscale('log'); S.ticks(ax, 'x', [16, 64, 256, 1024]); ax.set_xlim(13, 1260)
    ax.axhline(1, color=S.GRAY, lw=.6, ls=S.REFERENCE, zorder=0)
    ax.set_xlabel('Network size $M$')
    if which == 'onset':
        ax.set_ylim(.15, 1.04); S.ticks(ax, 'y', [.2, .4, .6, .8, 1.0], ['0.2', '0.4', '0.6', '0.8', '1.0']); ax.set_ylabel(r'Onset mortality $\theta_T$')
        ax.text(22, .992, r'$\theta_H$', fontsize=6.3, color=S.GRAY, va='top', ha='center')
        ax.text(330, .905, 'BA = lattice', fontsize=5.8, color=S.INK, ha='center', va='top')
        loc = ('upper left', (0.0, .755))
    else:
        ax.set_yscale('log'); ax.set_ylim(.93, 9); S.ticks(ax, 'y', [1, 2, 4, 8]); ax.set_ylabel(r'Terminal mortality $\theta_{\mathrm{end}}$')
        ax.text(900, 1.015, r'$\theta_H$', fontsize=6.3, color=S.GRAY, va='bottom', ha='center')
        # scaling of the BA end at weak dispersal (fitted slopes 0.27 at D_N = 0 and 0.01), drawn as a small parallel arrow
        x0, x1 = 45, 380; c0 = 2.6
        ax.annotate('', (x1, c0*(x1/x0)**.25), (x0, c0), arrowprops=dict(arrowstyle='->', lw=.7, color=S.INK, shrinkA=0, shrinkB=0))
        ax.text(150, c0*(150/x0)**.25*.9, r'$\propto M^{1/4}$', fontsize=6.3, color=S.INK, rotation=14, ha='center', va='top')
        loc = ('upper left', (0.0, 1.0))
    handles = [Line2D([], [], color=S.INK, lw=.9, marker='o', mfc='white', ms=3.2, label='BA'),
               Line2D([], [], color=S.INK, lw=.9, ls=NET['olat']['ls'], marker='s', mfc='white', ms=3, label='Lattice')]
    ax.legend(handles=handles, loc=loc[0], bbox_to_anchor=loc[1], ncol=2, handlelength=2.0, fontsize=5.8, columnspacing=1.0)
    S.save(fig, OUT, name)

def main():
    setup(); rows = load()
    print('points', len(rows), {(t, d): sum(r['tag'] == t and r['DN'] == d for r in rows) for t in NET for d in DNS})
    draw(rows, 'onset', 'Figure_2_e'); draw(rows, 'end', 'Figure_2_f')

if __name__ == '__main__':
    main()
