"""Shared visual language for the 2026-10-29 main-figure redraw (see REDRAW_PLAN.md).

Modelled on analysis/np_feasibility_checks_20261028/BA_SIZE_SCALING.png: boxed axes with inward ticks,
open markers for observations, solid lines for theory/continuation, dashed for unstable/guides,
dash-dot grey for theta_H, direct labels, no in-panel titles. One encoding per variable per figure.
"""
from package_paths import WORK, FIGURE_WORK
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

INK = '#252B30'; GRAY = '#7B858B'; LIGHT = '#C7CED0'; FAINT = '#E6EAEB'
# Population dispersal: single-hue blue sequential (OKLab L 0.80 -> 0.36, adjacent dE ~10).
DN_COLORS = {0.01: '#9CC3DC', 0.03: '#6FA3CA', 0.1: '#4A84B2', 0.2: '#2B6596', 0.3: '#123F66'}
DN_MARK = {0.01: 'o', 0.03: 'v', 0.1: 's', 0.2: 'D', 0.3: '^'}
# Degree exponent: single-hue warm sequential.
GAMMA_COLORS = {2.5: '#E2A35A', 3.0: '#C2702E', 3.5: '#8F4719', 5.0: '#55280E'}
GAMMA_MARK = {2.5: 'o', 3.0: 's', 3.5: 'D', 5.0: '^'}
# Network family: Okabe-Ito subset without orange/yellow (deutan min dE 7.5 -> always with marker + label).
FAMILY_COLORS = {'BA': '#0072B2', 'WS': '#56B4E9', 'ER': '#009E73', 'RR': '#CC79A7', 'Lattice': '#D55E00',
                 'Open grid': '#C8C8C8', 'River': '#1A1A1A'}
FAMILY_LABEL = {'BA': 'BA', 'WS': 'WS', 'ER': 'ER', 'RR': '4-regular', 'Lattice': 'Periodic grid',
                'Open grid': 'Open grid', 'River': 'River'}
FAMILY_MARK = {'BA': 'o', 'WS': 's', 'ER': '^', 'RR': 'D', 'Lattice': 'v', 'Open grid': 'P', 'River': 'h'}
# Roles on the star and on the geometric network.
HUB = '#6C3483'; LEAF = '#BF4054'
CORE = ['#6C3483', '#BF4054', '#9A7300', '#2E7D6B', '#555555', '#3E6FB0']
UNSTABLE = (0, (3, 2)); GUIDE = (0, (3, 2)); REFERENCE = (0, (5, 2, 1, 2)); ESTIMATE = (0, (1, 1.6))

def apply():
    from figure_style import apply_figure_style
    apply_figure_style(frame='boxed', font='Arial', sizes=(8.5, 7, 7))
    mpl.rcParams['savefig.bbox'] = None
    mpl.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'stix', 'font.size': 8.5,
        'axes.labelsize': 8.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': .65, 'xtick.major.width': .65, 'ytick.major.width': .65, 'xtick.minor.width': .5,
        'ytick.minor.width': .5, 'xtick.major.size': 2.7, 'ytick.major.size': 2.7, 'xtick.minor.size': 1.6,
        'ytick.minor.size': 1.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True,
        'ytick.right': True, 'axes.labelpad': 3, 'xtick.major.pad': 2.2, 'ytick.major.pad': 2.2,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 300, 'figure.dpi': 150,
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.edgecolor': INK, 'legend.frameon': False, 'legend.handletextpad': .35, 'legend.borderaxespad': .35,
        'legend.labelspacing': .3, 'lines.solid_capstyle': 'round'})

def figure(width_mm, height_mm):
    apply(); return plt.figure(figsize=(width_mm/25.4, height_mm/25.4))

def letter(ax, s, dx=-0.16, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, weight='bold', size=10.5, va='bottom', ha='left', color=INK)

def ticks(ax, axis, values, labels=None, minor=None):
    a = ax.xaxis if axis == 'x' else ax.yaxis
    a.set_major_locator(FixedLocator(values))
    a.set_major_formatter(FixedFormatter(labels if labels is not None else [f'{v:g}' for v in values]))
    a.set_minor_locator(FixedLocator(minor) if minor is not None else NullLocator())

def theta_H(ax, horizontal=True, label_xy=None, value=1.0):
    (ax.axhline if horizontal else ax.axvline)(value, color=GRAY, lw=.7, ls=REFERENCE, zorder=0)
    if label_xy is not None:
        ax.text(*label_xy, r'$\theta_H$', color=GRAY, fontsize=7, ha='left', va='bottom')

def open_marker(ax, x, y, color, marker='o', s=12, lw=.75, z=3, **kw):
    return ax.scatter(x, y, s=s, marker=marker, facecolor='white', edgecolor=color, lw=lw, zorder=z, **kw)

def save(fig, directory, stem):
    d = Path(directory); d.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0)                      # transparent canvas: panels sit on the composite's coloured group boxes
    for ax in fig.axes: ax.set_facecolor('white')
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(d/f'{stem}.{ext}')
    plt.close(fig)
