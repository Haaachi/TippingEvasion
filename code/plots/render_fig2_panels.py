"""Figure 2 as separate square panels (see REDRAW_PLAN.md, Fig. 2). No background shading; jumps are dashed
connectors in the curve colour; the evasion window is marked inside the trajectory panels.
Outputs: figures/Figure_2/square_panels/Figure_2_{a,b,c,d,legend}.{png,pdf,svg}."""
from package_paths import WORK, FIGURE_WORK
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clean_style as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = str(FIGURE_WORK)
PA = os.path.join(HERE, 'Figure_2', 'Panel_a')
SRC = os.path.join(HERE, '..', 'analysis', 'three_questions_data')
OUT = os.path.join(HERE, 'Figure_2', 'square_panels')
SAMPLE_FAM = {'BA_N16_5_r00': 'BA', 'WS_N16_0p5_r00': 'WS', 'ER_N16_None_r00': 'ER', 'Lattice_N16_None_r00': 'Lattice',
              'LatticeOpen_N16_4x4_r00': 'Open grid', 'BearValley_SSN2_netID1': 'River'}
FAM_MAP = {'BA': 'BA', 'WS': 'WS', 'ER': 'ER', 'RR': 'RR', 'Lattice': 'Lattice', 'LatticeOpen': 'Open grid', 'Empirical': 'River'}
COL = dict(S.FAMILY_COLORS); COL['Open grid'] = '#8C6D46'
ALL_ORDER = ['BA', 'ER', 'WS', 'RR', 'Lattice', 'Open grid', 'River']
JUMP = (0, (2.2, 1.6))
# square axes of 1.45 in inside a compact canvas
W, H = 1.98, 1.92; AX = [0.43/W, 0.36/H, 1.45/W, 1.45/H]

def setup():
    S.apply()
    import matplotlib as mpl
    mpl.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
                         'legend.fontsize': 6, 'axes.labelpad': 2, 'xtick.major.size': 2.3, 'ytick.major.size': 2.3})

def panel():
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes(AX); return fig, ax

def homogeneous(th, high=True):
    s = np.sqrt(np.clip(1 - th**2, 0, None)); return (1 + s)/th if high else (1 - s)/th

def trajectories():
    rows = list(csv.DictReader(open(os.path.join(PA, 'TRAJECTORY_PLOT_DATA.csv'))))
    meta = json.load(open(os.path.join(PA, 'TRAJECTORY_SOURCES.json'))); out = {}
    for m in meta:
        R = [r for r in rows if float(r['DN']) == m['DN'] and r['sample'] == m['sample']]
        out[(m['DN'], m['sample'])] = dict(theta=np.array([float(r['theta']) for r in R]), N=np.array([float(r['N_i']) for r in R]),
                                          status=np.array([int(r['status']) for r in R]), jumps=set(int(j) for j in m['dashed_jump_indices']))
    return out

def trajectory_panel(T, uni, DN, xlim, ylim, xt, yt, name):
    fig, ax = panel()
    th = np.linspace(.2, 1, 400); hb = homogeneous(th)
    lo, hi = uni['stable_all_until'], uni['unstable_all_after']
    ax.plot(th[th <= lo], hb[th <= lo], color=S.GRAY, lw=.8, zorder=1)
    m = (th >= lo) & (th <= hi); ax.plot(th[m], hb[m], color=S.GRAY, lw=.75, ls=S.REFERENCE, zorder=1)
    ax.plot(th[th >= hi], hb[th >= hi], color=S.GRAY, lw=.75, ls=S.UNSTABLE, zorder=1)
    ax.plot(th, homogeneous(th, False), color=S.GRAY, lw=.75, ls=S.UNSTABLE, zorder=1)
    ax.axvline(1, color=S.GRAY, lw=.6, ls=S.REFERENCE, zorder=0)
    ax.scatter([1], [1], s=10, marker='s', facecolor='white', edgecolor=S.GRAY, lw=.7, zorder=5)
    ends = []
    for smp, fam in SAMPLE_FAM.items():
        d = T[(DN, smp)]; th_, n_, st, jumps = d['theta'], d['N'], d['status'], d['jumps']; col = COL[fam]
        idx = np.flatnonzero(st == 2)
        segs = []; cur = []
        for k in idx:
            if cur and (k - cur[-1] > 1 or k in jumps): segs.append(cur); cur = []
            cur.append(k)
        if cur: segs.append(cur)
        for sg in segs:
            x, y = th_[sg], n_[sg]
            ax.plot(x[x <= 1], y[x <= 1], color=col, lw=.7, zorder=3)
            ax.plot(x[x >= 1], y[x >= 1], color=col, lw=1.15, zorder=4)
        for a_, b_ in zip(segs[:-1], segs[1:]):      # dashed connector across every jump
            ax.plot([th_[a_[-1]], th_[b_[0]]], [n_[a_[-1]], n_[b_[0]]], color=col, lw=.6, ls=JUMP, zorder=3)
        ax.scatter([th_[idx[0]]], [n_[idx[0]]], s=9, marker='D', facecolor='white', edgecolor=col, lw=.65, zorder=6)
        ax.scatter([th_[idx[-1]]], [n_[idx[-1]]], s=13, marker='o', facecolor='white', edgecolor=col, lw=.75, zorder=6)
        ends.append(th_[idx[-1]])
    yb = ylim[0] + .06*(ylim[1] - ylim[0])
    ax.annotate('', (max(ends), yb), (1, yb), arrowprops=dict(arrowstyle='<->', lw=.6, color=S.INK, shrinkA=0, shrinkB=0, mutation_scale=5), zorder=2)
    ax.text((1 + max(ends))/2, yb + .015*(ylim[1] - ylim[0]), 'evasion window', fontsize=5.8, ha='center', va='bottom', color=S.INK)
    ax.text(1, ylim[1] - .02*(ylim[1] - ylim[0]), r' $\theta_H$', fontsize=6.3, color=S.GRAY, va='top', ha='left')
    ax.text(.97, .95, f'$D_N={DN:g}$', transform=ax.transAxes, ha='right', va='top', fontsize=6.5)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); S.ticks(ax, 'x', xt, [f'{v:g}' for v in xt]); S.ticks(ax, 'y', yt)
    ax.set_xlabel(r'Mortality $\theta$'); ax.set_ylabel(r'Population density $N_{i^\ast}$')
    S.save(fig, OUT, name)

def single_mode_onset(lam, D):
    """Exact pre-fold Turing onset of a single Laplacian mode lam on the high homogeneous branch (same bisection as
    campaign.onset); nan where D(2+lam) >= 1. lam = 2 is the two-patch network."""
    D = np.asarray(D, float); lo = np.zeros_like(D); hi = np.full_like(D, lam/(lam + 2))
    for _ in range(65):
        s = (lo + hi)/2; v = np.sqrt(1 - s*s)*(lam - (lam + 2)*s)/(lam*((lam + 2) - lam*s))
        lo = np.where(v > D, s, lo); hi = np.where(v > D, hi, s)
    t = np.sqrt(1 - ((lo + hi)/2)**2); return np.where(D*(2 + lam) < 1, t, np.nan)

def family_panels():
    """c: network-family observed onset (mean and min-max bars), family-mean spectral prediction (lines), infinite-heterogeneity limit (optimum over all spectral modes).
    Dotted: two patches (single mode lambda = 2), the latest onset of any network as D_N -> 0.
    d: network-family terminal mortality (mean and min-max bars), family-mean observed end (lines)."""
    fam = list(csv.DictReader(open(os.path.join(SRC, 'F2_FAMILY_MEANS.csv'))))
    P = json.load(open(os.path.join(HERE, '..', 'analysis', 'figure2_paired_entry_exit', 'PAIRED_DATA.json')))
    cases = [c for c in P['cases'] if c['included']]; disp = set(round(v, 6) for v in P['display_DN'])
    theory = np.load(str(WORK / 'Computation/campaigns/turing_onset_Dv1_20261008/analysis/FIGURE2A_THEORY_FRAME.npz'))
    GR = str(WORK / 'Computation/campaigns/fig34_forest_accessibility_20261010/analysis/capacity/graphs/')
    summaries = []
    for which, name in [('onset', 'Figure_2_c'), ('end', 'Figure_2_d')]:
        fig, ax = panel()
        for f0 in ALL_ORDER:
            C = [c for c in cases if FAM_MAP[c['family']] == f0 and round(c['DN'], 6) in disp]
            x, means, lows, highs = [], [], [], []
            for dn in sorted({c['DN'] for c in C}):
                group = [c for c in C if c['DN'] == dn]
                values = np.array([c['entry_mean'] if which == 'onset' else c['highest_exit'] for c in group], dtype=float)
                assert np.all(np.isfinite(values)), (which, f0, dn)
                mean, low, high = float(values.mean()), float(values.min()), float(values.max())
                x.append(dn); means.append(mean); lows.append(low); highs.append(high)
                summaries.append(dict(panel=which, family=f0, DN=dn, networks=len(values),
                                      mean=mean, minimum=low, maximum=high))
            if not x: continue
            means, lows, highs = map(np.asarray, [means, lows, highs])
            errors = np.array([means-lows, highs-means])
            assert errors.min() > -1e-12  # Roundoff for identical observations.
            ax.errorbar(x, means, yerr=np.maximum(errors, 0),
                        fmt=S.FAMILY_MARK[f0], ms=2.5, mfc='white', mec=COL[f0], mew=.55,
                        ecolor=COL[f0], elinewidth=.55, capsize=1.1, capthick=.5,
                        linestyle='none', zorder=4)
        for f0 in ALL_ORDER:
            R = sorted([r for r in fam if FAM_MAP[r['family']] == f0], key=lambda r: float(r['DN']))
            x = np.array([float(r['DN']) for r in R])
            key = 'theta_T_mean' if which == 'onset' else 'theta_end_mean'
            y = np.array([float(r[key]) if r[key] else np.nan for r in R])
            ax.plot(x, y, color=COL[f0], lw=.95, zorder=3)
        ax.set_xscale('log'); S.ticks(ax, 'x', [1e-3, 1e-2, 1e-1], [r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$']); ax.set_xlim(8e-4, .55)
        ax.axhline(1, color=S.GRAY, lw=.6, ls=S.REFERENCE, zorder=0)
        ax.set_xlabel(r'Population dispersal $D_N$')
        if which == 'onset':
            Dt = theory['D_N']; ct = theory['continuous_theta']; m = (Dt >= 8e-4) & np.isfinite(ct)
            ax.plot(Dt[m], ct[m], color=S.INK, lw=.8, ls=S.GUIDE, zorder=4)
            D2 = np.geomspace(8e-4, .25, 300); ax.plot(D2, single_mode_onset(2., D2), color=S.INK, lw=.8, ls=S.ESTIMATE, zorder=4)
            ax.text(1.5e-3, .878, 'two patches', fontsize=5.6, color=S.INK, va='bottom')   # latest onset of any network as D_N -> 0
            ax.set_ylim(.4, 1.06); S.ticks(ax, 'y', [.4, .6, .8, 1.0], ['0.4', '0.6', '0.8', '1.0']); ax.set_ylabel(r'Onset mortality $\theta_T$')
            ax.text(1e-3, 1.005, r'$\theta_H$', fontsize=6.3, color=S.GRAY, va='bottom')
            ax.annotate('networks\nconverge', (.042, .8), (.15, .64), fontsize=5.8, color=S.INK, ha='center', va='center', linespacing=1.0,
                        arrowprops=dict(arrowstyle='->', lw=.55, color=S.INK, shrinkA=2, shrinkB=1, connectionstyle='arc3,rad=-.25'))
            key = ax.errorbar([], [], yerr=[], fmt='o', ms=2.5, mfc='white', color=S.GRAY, lw=.55, capsize=1.1)
            ax.legend([key, Line2D([], [], color=S.GRAY, lw=.95), Line2D([], [], color=S.INK, lw=.8, ls=S.GUIDE)],
                      ['mean + range', 'theory mean', 'spectral envelope'], loc='lower right', handlelength=1.6, fontsize=5.6)
        else:
            ax.set_ylim(.84, 2.95); S.ticks(ax, 'y', [1, 1.5, 2, 2.5], ['1.0', '1.5', '2.0', '2.5']); ax.set_ylabel(r'Terminal mortality $\theta_{\mathrm{end}}$')
            ax.text(1e-3, .985, r'$\theta_H$', fontsize=6.3, color=S.GRAY, va='top')
            ax.annotate('differences\nvanish', (.2, 1.22), (.04, 1.24), fontsize=5.8, color=S.INK, ha='center', va='center', linespacing=1.0,
                        arrowprops=dict(arrowstyle='->', lw=.55, color=S.INK, shrinkA=2, shrinkB=1, connectionstyle='arc3,rad=.2'))
            key = ax.errorbar([], [], yerr=[], fmt='o', ms=2.5, mfc='white', color=S.GRAY, lw=.55, capsize=1.1)
            ax.legend([key], ['mean + range'], loc='upper right', handlelength=1.6, fontsize=5.6)
        S.save(fig, OUT, name)
    with open(os.path.join(OUT, 'Figure_2_family_summary.json'), 'w') as handle:
        json.dump({'bars': 'minimum to maximum across included networks; equal graph weights', 'rows': summaries}, handle, indent=2)

def legend_panel():
    """Two legends for the composite, saved tight to their content: line/marker styles of a, b (left box) and
    family colours of a-d (right box)."""
    def save_tight(fig, name):
        fig.patch.set_alpha(0)
        for ext in ('png', 'pdf', 'svg'): fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', pad_inches=.01)
        plt.close(fig)
    fig = plt.figure(figsize=(W, .4))
    h = [Line2D([], [], color=S.INK, marker='D', mfc='white', lw=0, ms=3), Line2D([], [], color=S.INK, marker='o', mfc='white', lw=0, ms=3.4),
         Line2D([], [], color=S.INK, lw=.6, ls=JUMP), Line2D([], [], color=S.GRAY, lw=.8), Line2D([], [], color=S.GRAY, lw=.75, ls=S.UNSTABLE)]
    fig.legend(h, ['first pattern', 'last living', 'jump', 'homog., stable', 'homog., unstable'], loc='center', ncol=3,
               fontsize=5.6, columnspacing=.7, handlelength=1.4, labelspacing=.25, handletextpad=.3)
    save_tight(fig, 'Figure_2_legend_styles')
    fig = plt.figure(figsize=(2*W, .3))
    handles = [Line2D([], [], color=COL[f], marker=S.FAMILY_MARK[f], mfc='white', ms=3.2, lw=.9) for f in ALL_ORDER]
    fig.legend(handles, [S.FAMILY_LABEL[f] for f in ALL_ORDER], loc='center', ncol=7, fontsize=5.8, columnspacing=.9, handlelength=1.5)
    save_tight(fig, 'Figure_2_legend_families')

def main():
    setup()
    T = trajectories(); uni = {u['DN']: u for u in json.load(open(os.path.join(PA, 'UNIFORM_BRANCHES.json')))}
    trajectory_panel(T, uni[0.01], 0.01, (.45, 2.75), (0, 7.6), [.5, 1, 1.5, 2, 2.5], [0, 2, 4, 6], 'Figure_2_a')
    trajectory_panel(T, uni[0.1], 0.1, (.45, 2.75), (0, 4.4), [.5, 1, 1.5, 2, 2.5], [0, 1, 2, 3, 4], 'Figure_2_b')   # same theta axis as a
    family_panels(); legend_panel()

if __name__ == '__main__':
    main()
