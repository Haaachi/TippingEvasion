"""Figure 4a: spatial pattern reorganization in continuous media and on networks.
Three cells, drawn natively (no simulation data):
  1 continuum      representative gap, stripe and spot patterns as conditions deteriorate
  2 symmetric      on a vertex-transitive network the same jump happens at a symmetry-breaking branch point; the exits are
                   rotations of each other, so every route has the same fate
  3 heterogeneous  inequivalent patches make the exits inequivalent; the sign (or direction) of the critical
                   perturbation picks a refuge, and the refuges persist to different pressures
Node shading uses the population ramp of panels b-e (white = empty, dark = high)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.colors import LinearSegmentedColormap
import clean_style as S

TEAL, ORANGE = '#168C88', '#D78A2E'
RINGC = '#2F6F9F'
POP = LinearSegmentedColormap.from_list('population', ['#FFFFFF', '#C9D3DA', '#7F93A3', '#3E5566', '#1B2A35'])
W_IN, H_IN = 6.86, 1.6


def arrow(ax, a, b, color=S.INK, lw=.7, rad=0., ms=6, style='-|>', z=4):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0, zorder=z))


def nodes(ax, xy, vals, size, z=5):
    v = np.clip(np.asarray(vals, float), 0, 1)
    ax.scatter(xy[:, 0], xy[:, 1], s=(1.2 + 9*v) if len(v) > 5 else (3 + 14*v), c=v, cmap=POP, vmin=0, vmax=1, edgecolors=S.INK, linewidths=.3, zorder=z)


def ring(ax, c, r, vals, size=9):
    n = len(vals); a = np.pi/2 - 2*np.pi*np.arange(n)/n; xy = np.c_[c[0] + r*np.cos(a), c[1] + r*np.sin(a)]
    closed = np.vstack([xy, xy[0]])
    ax.plot(closed[:, 0], closed[:, 1], color=S.GRAY, lw=.35, zorder=3)
    nodes(ax, xy, vals, size)


def star(ax, c, r, vals, size=12):
    xy = np.array([c] + [(c[0] + r*dx, c[1] + r*dy) for dx, dy in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
    for p in xy[1:]: ax.plot([c[0], p[0]], [c[1], p[1]], color=S.GRAY, lw=.35, zorder=3)
    nodes(ax, xy, vals, size)


def cell(fig, x0, w, title, sub):
    ax = fig.add_axes([x0, 0, w, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(.5, .97, title, fontsize=6.6, fontweight='bold', ha='center', va='top', color=S.INK)
    ax.text(.5, .87, sub, fontsize=5.6, ha='center', va='top', color=S.GRAY, linespacing=1.1)
    return ax


def continuum(fig, x0, w):
    ax = cell(fig, x0, w, 'Continuous medium', 'Spatial pattern reorganization')
    grid = np.linspace(0, 1, 240)
    X, Y = np.meshgrid(grid, grid)
    spots = np.zeros_like(X)
    for row in range(-1, 5):
        for col in range(-1, 5):
            cx = .15 + col*.34 + (row % 2)*.17
            cy = .15 + row*.30
            spots += np.exp(-((X-cx)**2 + (Y-cy)**2)/(.076**2))
    fields = [(.58-spots, 'Gaps'),
              (np.sin(2*np.pi*(3*X + .13*np.sin(2*np.pi*Y))) - .02, 'Stripes'),
              (spots-.62, 'Spots')]
    tile_w = .267*w
    tile_h = tile_w*fig.get_figwidth()/fig.get_figheight()
    for j, (field, title) in enumerate(fields):
        xx = x0 + (.045 + j*.318)*w
        a = fig.add_axes([xx, .25, tile_w, tile_h])
        a.contourf(X, Y, field, levels=[field.min()-1, 0, field.max()+1],
                   colors=['#F5F8FA', RINGC], antialiased=True)
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_lw(.4); sp.set_color(S.LIGHT)
        a.set_title(title, fontsize=5.6, pad=3, color=S.INK, loc='center')
    arrow(ax, (.08, .17), (.94, .17), lw=.6, ms=5)
    ax.text(.51, .08, r'Increasing mortality $\theta$', fontsize=5.6,
            ha='center', va='center', color=S.INK)


def symmetric(fig, x0, w):
    ax = cell(fig, x0, w, 'Symmetric network', 'same jump at a symmetry-breaking\nbranch point; exits are rotations')
    four = [1, 0, 1, 0, 1, 0, 1, 0]; twoA = [1, 0, 0, 0, 1, 0, 0, 0]; twoB = [0, 0, 1, 0, 0, 0, 1, 0]
    ring(ax, (.2, .45), .1, four)
    ax.scatter([.36], [.45], s=16, marker='^', color=S.INK, zorder=6)
    arrow(ax, (.39, .5), (.56, .62), rad=-.15); arrow(ax, (.39, .4), (.56, .28), rad=.15)
    ring(ax, (.68, .64), .085, twoA, 7); ring(ax, (.68, .26), .085, twoB, 7)
    ax.text(.68, .45, '=', fontsize=9, ha='center', va='center', color=S.INK)
    ax.text(.86, .45, 'one\nfate', fontsize=5.6, ha='center', va='center', color=RINGC, linespacing=1.05)
    ax.text(.2, .27, 'every second\npeak dies', fontsize=5.2, ha='center', va='center', color=S.GRAY, linespacing=1.05)


def heterogeneous(fig, x0, w):
    ax = cell(fig, x0, w, 'Heterogeneous network', 'inequivalent patches make the exits\ninequivalent: the perturbation decides')
    star(ax, (.17, .45), .075, [.55, .5, .5, .5, .5])
    ax.scatter([.3], [.45], s=15, marker='D', facecolor='white', edgecolor=S.GRAY, lw=.6, zorder=6)
    arrow(ax, (.33, .5), (.47, .63), rad=-.15, color=S.HUB); arrow(ax, (.33, .4), (.47, .27), rad=.15, color=S.LEAF)
    ax.text(.37, .64, '+', fontsize=7, color=S.HUB, ha='center', va='center'); ax.text(.37, .26, '−', fontsize=7, color=S.LEAF, ha='center', va='center')
    star(ax, (.56, .64), .065, [1, .05, .05, .05, .05], 10); star(ax, (.56, .26), .065, [.05, 1, .05, .05, .05], 10)
    for y, L, c, lab in ((.64, .3, S.HUB, 'hub refuge'), (.26, .19, S.LEAF, 'leaf refuge')):
        ax.plot([.66, .66 + L], [y, y], color=c, lw=3.2, alpha=.55, solid_capstyle='butt')
        ax.scatter([.66 + L], [y], s=11, facecolor='white', edgecolor=S.INK, lw=.6, zorder=6)
        ax.text(.66, y + .085, lab, fontsize=5.2, color=c, ha='left', va='center')
    ax.text(.81, .45, 'different\ncapacities', fontsize=5.2, color=S.GRAY, ha='center', va='center', linespacing=1.05)


def feasibility(fig, x0, w):
    ax = cell(fig, x0, w, 'Feasibility of the best refuge', 'an intermediate branch reconnects at $D_A$:\nthe route to the better refuge is cut')
    for k, (xa, lab) in enumerate(((.03, r'$D_N<D_A$'), (.33, r'$D_N>D_A$'))):
        a = fig.add_axes([x0 + (xa + .02)*w, .1, .26*w, .52]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_lw(.5); sp.set_color(S.GRAY)
        t = np.linspace(0, 1, 100)
        if k == 0:
            a.plot(t, .55 + .32*((t - .5)/.5)**2, color=S.HUB, lw=1.); a.plot(t, .42 - .3*((t - .5)/.5)**2, color=S.GRAY, lw=.7, ls=S.UNSTABLE)
            arrow(a, (.18, .75), (.82, .75), lw=.6, ms=4.5, color=S.HUB, rad=.32); a.plot(np.linspace(0, 1, 50), .1 + .02*np.linspace(0, 1, 50), color=S.LEAF, lw=1.)
        else:
            u = np.linspace(0, 1, 60)
            a.plot(.38 - .28*u**2, .52 + .3*u, color=S.HUB, lw=1.); a.plot(.38 - .3*u**2, .52 - .32*u, color=S.GRAY, lw=.7, ls=S.UNSTABLE)
            a.plot(.64 + .28*u**2, .56 + .3*u, color=S.HUB, lw=1.); a.plot(.64 + .3*u**2, .56 - .32*u, color=S.GRAY, lw=.7, ls=S.UNSTABLE)
            a.plot(np.linspace(.15, 1, 50), .12 + .02*np.linspace(0, 1, 50), color=S.LEAF, lw=1.)
            a.scatter([.38], [.52], s=10, facecolor='white', edgecolor=S.INK, lw=.6, zorder=6)
            arrow(a, (.38, .5), (.38, .17), lw=.6, ms=4.5)
        a.set_title(lab, fontsize=5.6, pad=1.5, color=S.INK)
        a.set_xlabel(r'$\theta$', fontsize=5.4, labelpad=0, color=S.GRAY)
    b = fig.add_axes([x0 + .7*w, .13, .27*w, .44]); d = np.linspace(0, 1, 50); DA = .5
    b.axhline(0, color=S.GRAY, lw=.4); b.plot(d, -.5 + 0*d, color=TEAL, lw=.9); b.plot(d, d, color=ORANGE, lw=.9); b.plot(d, d - .5, color=S.INK, lw=1.)
    b.axvline(DA, color=S.INK, lw=.45, ls=':'); b.set_xlim(0, 1); b.set_ylim(-.75, 1.05); b.set_xticks([DA]); b.set_xticklabels(['$D_A$'], fontsize=5.4); b.set_yticks([])
    b.tick_params(length=1.5, pad=1)
    for sp in b.spines.values(): sp.set_lw(.5); sp.set_color(S.GRAY)
    b.text(.97, .93, 'population\ndrain', fontsize=4.9, color=ORANGE, ha='right', va='top', linespacing=1.)
    b.text(.03, -.62, 'resource pooling', fontsize=4.9, color=TEAL, ha='left', va='center')
    b.text(.97, .3, '$a$', fontsize=5.4, color=S.INK, ha='right', va='center')
    b.set_xlabel('$D_N$', fontsize=5.4, labelpad=0, color=S.GRAY)
    b.set_title('forcing on the\ncritical mode', fontsize=5.2, pad=1.5, color=S.INK, linespacing=1.)


def draw(path_stem):
    """Compact network comparison, aligned with the two numerical atlases."""
    fig = plt.figure(figsize=(6.86, 1.05))
    for j, title in enumerate(['Symmetric network', 'Heterogeneous network']):
        ax = fig.add_axes([j*.5, 0, .5, 1])
        ax.set(xlim=(0, 3.43), ylim=(0, 1.05)); ax.axis('off')
        ax.text(1.715, 1.015, title, fontsize=7, weight='bold', ha='center', va='top', color=S.INK)
        if j == 0:
            ring(ax, (.63, .45), .18, [1,0]*8)
            arrow(ax, (.91,.50),(1.44,.69),rad=-.10)
            arrow(ax, (.91,.40),(1.44,.23),rad=.10)
            ring(ax, (1.70,.70), .15, [1,0,0,0]*4)
            ring(ax, (1.70,.22), .15, [0,0,1,0]*4)
            ax.text(1.70,.46,'=',fontsize=10,ha='center',va='center',color=S.INK)
            ax.text(2.45,.46,'Equivalent refuges',fontsize=6,ha='center',va='center',color=RINGC)
        else:
            star(ax, (.48,.45), .13, [.55,.5,.5,.5,.5], 13)
            arrow(ax, (.71,.51),(1.21,.68),rad=-.10,color=S.HUB)
            arrow(ax, (.71,.39),(1.21,.23),rad=.10,color=S.LEAF)
            star(ax, (1.47,.70), .10, [1,.05,.05,.05,.05], 11)
            star(ax, (1.47,.22), .10, [.05,1,.05,.05,.05], 11)
            for y, length, col, label in [(.70,1.10,S.HUB,'Hub refuge'),(.22,.73,S.LEAF,'Leaf refuge')]:
                ax.plot([1.81,1.81+length],[y,y],color=col,lw=3,alpha=.55,solid_capstyle='butt')
                ax.scatter([1.81+length],[y],s=11,facecolor='white',edgecolor=S.INK,lw=.6,zorder=6)
                ax.text(1.81,y+.09,label,fontsize=6,color=col,ha='left',va='bottom')
    return fig


if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    import render_fig2_panels as F2
    F2.setup(); fig = draw('a'); fig.savefig('/tmp/claude-501/fig4a.png', dpi=300); print('ok')
