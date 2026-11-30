"""Figure 3 data panels (capacity only; see REDRAW_PLAN.md, Fig. 3). Same square canvas as Figure 2.
b  resource support s_c against degree for all patches of the 97 networks, with the exact degree band
c  single-core capacity of every patch of the Fig. 2a BA network against D_N; the upper envelope is the predicted maximum
d  predicted maximum capacity against the highest observed last living mortality, all network-D_N settings of Fig. 2c,d
Capacities are zeroth-order single-core closure values (upper estimates of the exact one-core fold; error O(q^2) in the
emigrant share q, Computation/campaigns/capacity_closure_accuracy_20261029). Outputs: Figure_3/square_panels/Figure_3_{b,c,d}."""
from package_paths import WORK, FIGURE_WORK
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clean_style as S
import render_fig2_panels as F2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

HERE = str(FIGURE_WORK)
OUT = os.path.join(HERE, 'Figure_3', 'square_panels')
CAP = str(WORK / 'Computation/campaigns/fig34_forest_accessibility_20261010/analysis/capacity')
PAIRED = os.path.join(HERE, '..', 'analysis', 'figure2_paired_entry_exit', 'PAIRED_DATA.json')
EXAMPLE = 'BA_N16_5_r00'                                  # the BA network of Fig. 2a
RES = LinearSegmentedColormap.from_list('resource', ['#CFE8E3', '#5FAEA4', '#0B4F49'])    # resource (teal) ramp
DEG = LinearSegmentedColormap.from_list('degree', ['#DCCDE8', '#9A72B5', '#3D1A4F'])       # degree (purple) ramp
W, H, AX = F2.W, F2.H, F2.AX
LEAK_DN = (0.01, 0.1, 0.3)                                 # population scales shown in b
POP = {0.01: '#EBC08C', 0.1: '#C47A28', 0.3: '#7A4512'}      # population (orange) ramp, matches panel a
TEAL_BAND = '#DCEFEB'                                      # exact band of the resource fraction

def nodes():
    return list(csv.DictReader(open(f'{CAP}/NODE_STRUCTURAL_SIGNATURES.csv')))

def panel_b(R):
    """Support and retention are the same forest-matrix quantity at two scales. For every patch, the fraction that leaves
    the core before it is replaced (resource deficit, scale D_R) or before it dies (population, scale D_N/kappa) is
    1 - [(I + tau L)^-1]_cc. Exporting the resource deficit raises capacity; exporting population lowers it."""
    fig, ax = F2.panel()
    k = np.array([float(r['degree']) for r in R]); G = np.array([float(r['forest_Gii']) for r in R])
    rng = np.random.default_rng(3); jit = lambda: k*np.exp(rng.uniform(-.07, .07, len(k)))
    kk = np.geomspace(1, 15, 200)
    ax.fill_between(kk, (kk/2)/(1 + kk/2), kk/(1 + kk), color=TEAL_BAND, lw=0, zorder=0)
    ax.scatter(jit(), 1 - G, s=3, color=RES(.75), lw=0, alpha=.8, zorder=3)
    ax.text(1.0, .95, 'Resource import\n'+r'$\eta_{R,c}=1-G_{cc}$', fontsize=5.6, color=RES(.85), va='top', linespacing=1.05)
    by = {(r['network_id'], int(r['node'])): float(r['degree']) for r in R}
    pts = {D: [] for D in LEAK_DN}
    for nid in sorted(set(r['network_id'] for r in R)):
        z = np.load(f'{CAP}/graphs/{nid}.npz')
        for D in LEAK_DN:
            i = int(np.argmin(abs(z['DN'] - D))); F = z['kappa'][i]/z['s']
            pts[D] += list(zip(z['degree'], 1 - F))
    for D in LEAK_DN:
        kd = np.array([p[0] for p in pts[D]]); ld = np.array([p[1] for p in pts[D]]); col = POP[D]
        ax.scatter(kd*np.exp(rng.uniform(-.07, .07, len(kd))), ld, s=3, color=col, lw=0, alpha=.8, zorder=3)
        j = kd == 14; ax.text(15.2, np.median(ld[j]) if j.any() else ld.max(), f'{D:g}', fontsize=5.6, color=col, va='center', ha='left')
    ax.text(2.45, .085, 'Population export\n'+r'$\eta_{N,c}=1-F_c$', fontsize=5.6, color=POP[.3], va='center', ha='left', linespacing=1.05)
    ax.text(15.2, .96, '$D_N$', fontsize=5.6, color=POP[.3], ha='left', va='center')
    ax.set_xscale('log'); S.ticks(ax, 'x', [1, 2, 4, 8, 14]); ax.set_xlim(.86, 19)
    ax.set_ylim(0, 1); S.ticks(ax, 'y', [0, .25, .5, .75, 1], ['0', '0.25', '0.5', '0.75', '1'])
    ax.set_xlabel('Patch degree $k_c$'); ax.set_ylabel('Import / export fraction')
    S.save(fig, OUT, 'Figure_3_b')

def panel_c(R):
    """The capacity ranking of patches changes with dispersal: the best patch moves from the hub to lower degree."""
    nid = next(r['network_id'] for r in R if r['sample_id'] == EXAMPLE)
    z = np.load(f'{CAP}/graphs/{nid}.npz'); D, kap, deg = z['DN'], z['kappa'], z['degree'].astype(int)
    m = (D >= 8e-4) & (D <= .5); D, kap = D[m], kap[m]
    fig, ax = F2.panel(); norm = plt.Normalize(deg.min() - 1, deg.max())
    for i in np.argsort(deg):
        ax.plot(D, kap[:, i], color=DEG(norm(deg[i])), lw=.7, zorder=2)
    env = kap.max(1); ax.plot(D, env, color=S.INK, lw=1.5, zorder=4, solid_capstyle='butt')
    win = np.argmax(kap, 1); sw = np.flatnonzero(np.diff(deg[win]) != 0) + 1
    sw = [j for j in sw if env[j] > 1]
    ax.scatter(D[sw], env[sw], s=7, facecolor='white', edgecolor=S.INK, lw=.6, zorder=5)
    ax.axhline(1, color=S.GRAY, lw=.6, ls=S.REFERENCE, zorder=0); ax.text(1e-3, 1.015, r'$\theta_H$', fontsize=6.3, color=S.GRAY, va='bottom')
    ax.text(1.2e-3, env[0] + .07, f'Hub, $k={deg[win[0]]}$', fontsize=5.8, color=S.INK, va='bottom')
    j = sw[-1]; ax.annotate(f'$k={deg[win[j]]}$', (D[j], env[j]), (.02, 1.3), fontsize=5.8, color=S.INK, ha='center',
                            arrowprops=dict(arrowstyle='->', lw=.5, color=S.INK, shrinkA=1, shrinkB=2))
    ax.set_xscale('log'); S.ticks(ax, 'x', [1e-3, 1e-2, 1e-1], [r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$']); ax.set_xlim(8e-4, .55)
    ax.set_ylim(.55, 3.0); S.ticks(ax, 'y', [1, 1.5, 2, 2.5], ['1.0', '1.5', '2.0', '2.5'])
    ax.set_xlabel(r'Population dispersal $D_N$'); ax.set_ylabel(r'Refuge capacity $\hat\kappa_c$')
    cax = ax.inset_axes([.08, .07, .36, .04])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DEG), cax=cax, orientation='horizontal')
    cb.set_ticks([4, 8, 12]); cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1); cb.outline.set_linewidth(.4)
    cax.set_title('patch degree', fontsize=5.6, pad=1.5)
    S.save(fig, OUT, 'Figure_3_c')
    return nid

def panel_d():
    """Maximum refuge capacity capacity against the highest observed last living mortality (all settings of Fig. 2c,d)."""
    P = json.load(open(PAIRED)); cache = {}; pts = []
    for c in P['cases']:
        if not c['included']: continue
        z = cache.setdefault(c['network_id'], np.load(f"{CAP}/graphs/{c['network_id']}.npz"))
        i = int(np.argmin(abs(z['DN'] - c['DN'])))
        if abs(z['DN'][i] - c['DN']) > 1e-9: continue
        pts.append((F2.FAM_MAP[c['family']], z['kappa_max'][i], c['highest_exit']))
    fig, ax = F2.panel()
    for f0 in F2.ALL_ORDER:
        x = np.array([p[1] for p in pts if p[0] == f0]); y = np.array([p[2] for p in pts if p[0] == f0])
        ax.scatter(x, y, s=2.4, color=F2.COL[f0], alpha=.5, lw=0, zorder=2)
    lim = (.75, 2.95); ax.plot(lim, lim, color=S.INK, lw=.7, zorder=3)
    ax.axhline(1, color=S.GRAY, lw=.6, ls=S.REFERENCE, zorder=0); ax.axvline(1, color=S.GRAY, lw=.6, ls=S.REFERENCE, zorder=0)
    x = np.array([p[1] for p in pts]); y = np.array([p[2] for p in pts]); r = np.corrcoef(x, y)[0, 1]
    ax.annotate('Unused capacity', (2.4, 2.22), (2.36, 1.63), fontsize=6, ha='center', va='top', linespacing=1,
                arrowprops=dict(arrowstyle='->', lw=.5, color=S.INK, shrinkA=1, shrinkB=1))
    ax.set_xlim(*lim); ax.set_ylim(*lim); S.ticks(ax, 'x', [1, 1.5, 2, 2.5], ['1.0', '1.5', '2.0', '2.5']); S.ticks(ax, 'y', [1, 1.5, 2, 2.5], ['1.0', '1.5', '2.0', '2.5'])
    ax.set_xlabel(r'Maximum refuge capacity $\hat\kappa_{\max}$'); ax.set_ylabel(r'Terminal mortality $\theta_{\mathrm{end}}$')
    S.save(fig, OUT, 'Figure_3_d')
    return pts

def main():
    F2.setup(); R = nodes(); panel_b(R); nid = panel_c(R); pts = panel_d()
    print('b patches', len(R), '| c network', nid, '| d settings', len(pts))

if __name__ == '__main__':
    main()
