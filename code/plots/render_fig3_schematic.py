"""Figure 3a: schematic of refuge capacity (resource collection, population retention, capacity = fold), in the icon style of
the early Figure 1a. Wide panel spanning the three square panels below it. Output: Figure_3/square_panels/Figure_3_a.
The small fold sketch is computed from the single-core closure for a four-leaf star hub (s = sqrt(3); D_N = 0.1)."""
from package_paths import WORK, FIGURE_WORK
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clean_style as S
import render_fig2_panels as F2
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, RegularPolygon

HERE = str(FIGURE_WORK); OUT = os.path.join(HERE, 'Figure_3', 'square_panels')
TEAL, ORANGE = '#22867D', '#C47A28'; PATCH_FILL, PATCH_EDGE = '#EEF4E9', '#2B2F2F'
ORG_FILL, ORG_EDGE = '#E8A33A', '#4A3112'
WIDTH = 3*F2.W + 2*2/72; HEIGHT = 1.78

def patch(ax, x, y, r, lw=1.0, alpha=1.0):
    ax.add_patch(Circle((x, y), r, facecolor=PATCH_FILL, edgecolor=PATCH_EDGE, lw=lw, alpha=alpha, zorder=2))

def organism(ax, x, y, sz=.05, alpha=1.0):
    ax.add_patch(Ellipse((x, y), sz*.95, sz*1.15, angle=-15, facecolor=ORG_FILL, edgecolor=ORG_EDGE, lw=.55, alpha=alpha, zorder=4))
    ax.add_patch(Circle((x + sz*.32, y + sz*.5), sz*.17, facecolor=ORG_FILL, edgecolor=ORG_EDGE, lw=.45, alpha=alpha, zorder=4))
    ax.add_patch(Ellipse((x - sz*.13, y + sz*.15), sz*.28, sz*.36, angle=-15, facecolor='white', edgecolor='none', alpha=.45*alpha, zorder=5))

def molecule(ax, x, y, sz=.022, alpha=1.0):
    """Filled resource block matching the flat-top hexagons in Figure 1a."""
    ax.add_patch(RegularPolygon((x, y), numVertices=6, radius=sz*1.5,
                               orientation=np.pi/6, facecolor='#91D2C4',
                               edgecolor='#206660', linewidth=.65,
                               alpha=alpha, zorder=4))

def arrow(ax, p, q, col, lw, rad=0.0, hs=4.5, z=3, alpha=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=f'-|>,head_length={hs*.09},head_width={hs*.055}', connectionstyle=f'arc3,rad={rad}',
                                 color=col, lw=lw, shrinkA=0, shrinkB=0, zorder=z, alpha=alpha, mutation_scale=10))

def toward(p, q, rp, rq):
    p, q = np.array(p), np.array(q); u = (q - p)/np.linalg.norm(q - p); return tuple(p + u*rp), tuple(q - u*rq)

def neighbourhood(ax, cx, cy, mode):
    R0, R1, R2 = .2, .12, .075; d1, d2 = .43, .3
    ang = np.deg2rad([30, 150, 210, 330])
    nb = [(cx + d1*np.cos(a), cy + d1*.86*np.sin(a)) for a in ang]
    shell = [[(x + d2*np.cos(a + s), y + d2*.86*np.sin(a + s)) for s in (-.42, .42)] for (x, y), a in zip(nb, ang)]
    if mode == 'resource':
        ax.add_patch(Ellipse((cx, cy), 2*(d1 + d2 + R2 + .06), 1.72*(d1 + d2 + R2 + .06)*.98, facecolor='#D9EEEA', edgecolor='none', zorder=0))
        for (x, y), sh in zip(nb, shell):
            for (u, v) in sh:
                patch(ax, u, v, R2, lw=.8); molecule(ax, u, v, .016)
                arrow(ax, *toward((u, v), (x, y), R2 + .01, R1 + .01), TEAL, .7, hs=3.5)
            patch(ax, x, y, R1, lw=.9); molecule(ax, x - .035, y + .02, .019); molecule(ax, x + .04, y - .03, .019)
            arrow(ax, *toward((x, y), (cx, cy), R1 + .01, R0 + .012), TEAL, 1.6, hs=5)
    else:
        ax.add_patch(Ellipse((cx, cy), 2*(d1 + R1 + .05), 1.72*(d1 + R1 + .05), facecolor='#F7E7D3', edgecolor='none', zorder=0))
        for (x, y), sh in zip(nb, shell):
            for (u, v) in sh: patch(ax, u, v, R2, lw=.6, alpha=.35)
            patch(ax, x, y, R1, lw=.9); organism(ax, x, y, .052, alpha=.42)
            arrow(ax, *toward((cx, cy), (x, y), R0 + .012, R1 + .01), ORANGE, 1.1, hs=4.2)
        (x, y) = nb[1]; a0 = np.deg2rad(150)
        arrow(ax, (x + .02, y + R1 + .005), (cx - .02, cy + R0 + .01), ORANGE, .7, rad=-.55, hs=3.5, z=6)
    patch(ax, cx, cy, R0, lw=1.2)
    for (u, v) in [(-.07, .05), (.06, .06), (0, -.07)]: organism(ax, cx + u, cy + v, .062)
    molecule(ax, cx - .085, cy - .075, .018); molecule(ax, cx + .09, cy - .04, .018)

def closure_branch(g, D, th):
    """Upper and lower single-core closure branches (core population) for a four-leaf star hub."""
    A = np.zeros((5, 5)); A[0, 1:] = A[1:, 0] = 1; L = np.diag(A.sum(1)) - A
    F = np.array([t*np.linalg.inv(t*np.eye(5) + D*L)[0, 0] for t in th]) if D > 0 else np.ones_like(th)
    disc = 1 - g*th**2/F**2; ok = disc >= 0; r = np.sqrt(np.where(ok, disc, np.nan))
    return (1 + r)/g*F/th, (1 - r)/g*F/th

def fold_sketch(fig, rect, w=.13):
    """Local fold geometry only: each single-core branch is drawn in a short window below its own fold, because the
    single-core description holds near the terminal fold, not along the whole history."""
    ax = fig.add_axes(rect); fine = np.linspace(.8, 1.9, 22001)
    cases = [(1.0, 0.0, S.GRAY, 'isolated'), (1/3, 0.0, TEAL, '+ collection'), (1/3, .1, S.INK, '+ emigration')]
    folds = []
    for g, D, col, lab in cases:
        up, _ = closure_branch(g, D, fine); tf = fine[np.isfinite(up)][-1]
        th = np.linspace(tf - w, tf, 400); up, lo = closure_branch(g, D, th); m = np.isfinite(up)
        ax.plot(th[m], up[m], color=col, lw=1.2, zorder=3); ax.plot(th[m], lo[m], color=col, lw=.85, ls=S.UNSTABLE, zorder=3)
        nf = .5*(up[m][-1] + lo[m][-1]); folds.append((tf, nf, col))
        ax.scatter([tf], [nf], s=13, facecolor='white', edgecolor=col, lw=.85, zorder=5)
        ax.plot([tf, tf], [0, nf], color=col, lw=.5, ls=(0, (1, 1.4)), zorder=1)
        label_x = tf - w*.55 - (.02 if lab == '+ collection' else 0)
        ax.text(label_x, np.nanmax(up[m]) + .1, lab, color=col, fontsize=5.6, ha='center', va='bottom')
    (t0, n0, _), (t1, n1, _), (t2, n2, _) = folds
    arrow(ax, (t0 + .01, .5), (t1 - .01, .5), TEAL, .9, hs=4); ax.text(.5*(t0 + t1), .56, 'collection', color=TEAL, fontsize=5.8, ha='center', va='bottom')
    arrow(ax, (t1 - .03, n1), (t2 + .04, n2), ORANGE, .9, hs=4); ax.text(.5*(t1 + t2), n1 - .1, 'emigration', color=ORANGE, fontsize=5.8, ha='center', va='top')
    ax.set_xlim(.82, 1.8); ax.set_ylim(.3, 3.1)
    S.ticks(ax, 'x', [t0, t2, t1], [r'$\theta_H$', r'$\hat\kappa_c$', r'$s_c$']); S.ticks(ax, 'y', [])
    for t, c in zip(ax.get_xticklabels(), [S.GRAY, S.INK, TEAL]): t.set_color(c)
    ax.set_xlabel(r'Mortality $\theta$', labelpad=1); ax.set_ylabel(r'Population density $N_c$', labelpad=2, fontsize=6)
    ax.tick_params(axis='x', length=0, pad=2.5)
    return ax

def main():
    F2.setup()
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WIDTH); ax.set_ylim(0, HEIGHT); ax.set_aspect('equal'); ax.set_axis_off()
    neighbourhood(ax, 1.0, .82, 'resource'); neighbourhood(ax, 2.95, .82, 'population')
    ax.text(1.0, 1.68, 'Resource sink', color=TEAL, fontsize=7.5, ha='center', va='top', weight='bold')
    ax.text(2.95, 1.68, 'Population source', color=ORANGE, fontsize=7.5, ha='center', va='top', weight='bold')
    fs = fold_sketch(fig, [4.42/WIDTH, .3/HEIGHT, 1.42/WIDTH, .98/HEIGHT])
    x0 = 4.42 + .71
    ax.text(x0, 1.68, 'Refuge capacity', fontsize=7.5, ha='center', va='top', weight='bold', color=S.INK)
    parts = [(r'$\hat\kappa_c=$', S.INK), (r'$s_c$', TEAL), (r'$\times\,F_c(\hat\kappa_c)$', ORANGE)]
    r = fig.canvas.get_renderer(); xs = x0 - .42
    for txt, col in parts:
        t = ax.text(xs, 1.47, txt, fontsize=7.5, ha='left', va='center', color=col)
        bb = t.get_window_extent(r).transformed(ax.transData.inverted()); xs = bb.x1 + .03
    fig.patch.set_alpha(0)
    for ext in ('png', 'pdf', 'svg'): fig.savefig(os.path.join(OUT, f'Figure_3_a.{ext}'), transparent=True)
    plt.close(fig)

if __name__ == '__main__':
    main()
