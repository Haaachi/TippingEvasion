"""Render Supplementary Figure S7: Full-system edge-D_N bifurcation diagrams paired with forward patch dynamics.

Matches the visual grammar of Main Text Figure 4c,d while directly juxtaposing:
- Left axis in each unit: full-system bifurcation diagram (theta, <N>) with solid stable branches,
  dashed unstable branches, translucent forward-route halo, event markers, and network pattern glyphs.
- Right axis in each unit (shared y-scale): actual M-patch forward time evolution N_i(t) right past
  destabilization, visually proving:
  * Top row (D_P < D_N < D_T): Turing instability at theta_T < theta_H genuinely forms a full-contrast
    spatial pattern (ptp N > 1.3), which then collapses because all patterned branches folded below theta_T.
  * Bottom row (D_T < D_N < D_P): without Turing onset, collapse at theta_H = 1 is strictly uniform
    (ptp N < 0.01, zero pattern formation) despite detached stable postfold attractors beyond theta_H.
"""
from __future__ import annotations

import argparse
import json
import types
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/derived/figure6_theory/FIG6_EDGE_BIFURCATIONS.json"
DEFAULT_OUT_DIR = ROOT / "output/supplementary"

S = types.ModuleType("style")
sp = ROOT / "code/plots/clean_style.py"
exec(compile(sp.read_text().replace("from package_paths import WORK, FIGURE_WORK\n", ""), str(sp), "exec"), S.__dict__)

RINGC = "#2F6F9F"
TEAL = "#2E7D6B"
UNST_COL = "#6C757D"
GAP_COL = "#F5D0CC"
PAT_SHADE = "#E3DCF2"
POP = LinearSegmentedColormap.from_list("population", ["#FFFFFF", "#C9D3DA", "#7F93A3", "#3E5566", "#1B2A35"])
TRACE_CMAP = LinearSegmentedColormap.from_list("trace_pop", ["#B7C4CE", "#6E90AA", "#2F6F9F", "#1B3A57"])
NMAX_GLYPH = 2.6

ROUTE_HALO = dict(color=S.INK, alpha=0.22, lw=4.2, solid_capstyle="round", solid_joinstyle="round", zorder=2)


def setup_style():
    S.apply()
    mpl.rcParams.update({
        "font.family": "Arial",
        "mathtext.fontset": "stix",
        "font.size": 6.8,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "legend.fontsize": 5.6,
        "axes.linewidth": 0.62,
        "xtick.major.width": 0.62,
        "ytick.major.width": 0.62,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "axes.labelpad": 2.2,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
    })


def note(ax, x, y, text, color=S.INK, ha="left", va="center", size=5.3, pad=0.35, alpha=0.90, **kw):
    return ax.text(
        x, y, text, fontsize=size, color=color, ha=ha, va=va,
        bbox=dict(facecolor="white", edgecolor="none", pad=pad, alpha=alpha),
        zorder=20, **kw,
    )


def plot_branch_segments(ax, pts, stable_color, lw_st=1.15, lw_un=0.62, un_alpha=0.64, z_st=5, z_un=3):
    th = np.array([p["theta"] for p in pts])
    y = np.array([p["meanN"] for p in pts])
    st = np.array([bool(p["stable"]) for p in pts])
    if len(th) < 2:
        return
    seg_st = st[:-1] & st[1:]
    cuts = np.r_[0, np.flatnonzero(np.diff(seg_st.astype(int)) != 0) + 1, len(seg_st)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        tt = th[a:b + 1]
        yy = y[a:b + 1]
        if seg_st[a]:
            ax.plot(tt, yy, color=stable_color, lw=lw_st, zorder=z_st, solid_capstyle="round")
        else:
            ax.plot(tt, yy, color=UNST_COL, lw=lw_un, ls=S.UNSTABLE, alpha=un_alpha, zorder=z_un)


def plot_homogeneous(ax, hom_u, hom_l, theta_T=None):
    tu = np.array([p["theta"] for p in hom_u])
    yu = np.array([p["meanN"] for p in hom_u])
    tl = np.array([p["theta"] for p in hom_l])
    yl = np.array([p["meanN"] for p in hom_l])
    if theta_T is not None and theta_T < 1.0:
        m_st = tu <= theta_T + 1e-12
        m_un = tu >= theta_T - 1e-12
        ax.plot(tu[m_st], yu[m_st], color=S.GRAY, lw=1.15, zorder=4)
        ax.plot(tu[m_un], yu[m_un], color=UNST_COL, lw=0.75, ls=S.UNSTABLE, zorder=3)
    else:
        ax.plot(tu, yu, color=S.GRAY, lw=1.15, zorder=4)
    ax.plot(tl, yl, color=UNST_COL, lw=0.68, ls=S.UNSTABLE, alpha=0.65, zorder=2)


def draw_marker(ax, x, y, kind, size=1.0, edgecolor=None):
    if kind == "fold":
        ax.scatter([x], [y], s=14 * size, marker="o", facecolor="white", edgecolor=edgecolor or S.INK, lw=0.8, zorder=10)
    elif kind == "onset":
        ax.scatter([x], [y], s=17 * size, marker="D", facecolor="white", edgecolor=S.HUB, lw=0.9, zorder=11)
    elif kind == "hopf":
        ax.scatter([x], [y], s=13 * size, marker="s", facecolor=S.INK, edgecolor="white", lw=0.35, zorder=10)
    elif kind == "witness":
        ax.scatter([x], [y], s=28 * size, marker="*", facecolor=S.LEAF, edgecolor="white", lw=0.35, zorder=12)


def add_glyph(fig, ax, anchor_xy, glyph_xy, N, A, coords, w_in=0.24, h_in=None, leader=True, nmax=NMAX_GLYPH, edge_lw=0.30, edge_alpha=0.65):
    """MUST be called AFTER ax.set_xlim and ax.set_ylim."""
    if h_in is None:
        h_in = w_in
    disp = ax.transData.transform(glyph_xy)
    fx, fy = fig.transFigure.inverted().transform(disp)
    fw, fh = fig.get_figwidth(), fig.get_figheight()
    ga = fig.add_axes([fx - 0.5 * w_in / fw, fy - 0.5 * h_in / fh, w_in / fw, h_in / fh], zorder=25)
    ga.set_facecolor("none")

    xy = np.asarray(coords, float).copy()
    xy = xy - xy.mean(axis=0)
    span_x = max(np.ptp(xy[:, 0]), 1e-9)
    span_y = max(np.ptp(xy[:, 1]), 1e-9)
    if span_y < 1e-6:
        xy[:, 0] = 2.0 * xy[:, 0] / span_x
        xy[:, 1] = 0.0
        ga.set_xlim(-1.16, 1.16)
        ga.set_ylim(-0.34, 0.34)
    else:
        scale = max(span_x, span_y)
        xy = 1.9 * xy / scale
        ga.set_xlim(-1.22, 1.22)
        ga.set_ylim(-1.22, 1.22)
        ga.set_aspect("equal")
    ga.axis("off")

    A_arr = np.asarray(A)
    edges = [xy[[i, j]] for i, j in zip(*np.where(np.triu(A_arr) > 0))]
    ga.add_collection(LineCollection(edges, colors=S.GRAY, linewidths=edge_lw, alpha=edge_alpha, zorder=1))

    nv = np.clip(np.asarray(N, float), 0.0, nmax)
    M = len(nv)
    if span_y < 1e-6:
        sizes = 3.2 + 9.5 * (nv / nmax)
    elif M <= 10:
        sizes = 4.2 + 16.5 * (nv / nmax)
    else:
        sizes = 2.6 + 9.5 * (nv / nmax)
    ga.scatter(xy[:, 0], xy[:, 1], s=sizes, c=nv, cmap=POP, vmin=0.0, vmax=nmax, edgecolors=S.INK, linewidths=0.28, zorder=2)

    if leader and anchor_xy is not None:
        ax.plot([anchor_xy[0], glyph_xy[0]], [anchor_xy[1], glyph_xy[1]], color=S.LIGHT, lw=0.52, zorder=1)
        ax.scatter([anchor_xy[0]], [anchor_xy[1]], s=5.5, color=S.INK, zorder=9)


def pick_point(pts, target_theta, want_stable=True, target_meanN=None):
    cand = [p for p in pts if (p["stable"] == want_stable)] if want_stable is not None else pts
    if not cand:
        cand = pts
    if target_meanN is not None:
        return min(cand, key=lambda p: ((p["theta"] - target_theta) / 0.02) ** 2 + ((p["meanN"] - target_meanN) / 0.2) ** 2)
    return min(cand, key=lambda p: abs(p["theta"] - target_theta))


def plot_trace_panel(fig, ax_t, g, ylim, is_pattern_collapse=True, glyph_xy=None, glyph_w=0.24, glyph_h=None, edge_lw=0.28, edge_alpha=0.6):
    tr = g["forward_trace"]
    t = np.asarray(tr["t_rel"], float)
    Nmat = np.asarray(tr["N_series"], float)  # (M, T)
    ptp = np.asarray(tr["ptp"], float)
    meanN = np.asarray(tr["meanN"], float)
    M = Nmat.shape[0]

    ax_t.set_facecolor("white")
    ax_t.set_ylim(*ylim)

    if is_pattern_collapse:
        ax_t.set_xlim(0.0, max(float(t[-1]) + 14.0, 174.0))
        # Shade the episode where spatial pattern contrast is clearly established (ptp > 0.25)
        mask = ptp > 0.25
        if np.any(mask):
            idx = np.where(mask)[0]
            ax_t.axvspan(t[idx[0]], t[idx[-1]], color=PAT_SHADE, alpha=0.65, zorder=0)

        # Plot every patch trajectory N_i(t), colored by its peak density so peaks & troughs stand out cleanly
        n_pk = np.asarray(tr["N_at_peak"], float)
        order = np.argsort(n_pk)
        for i in order:
            v = np.clip(n_pk[i] / 1.4, 0.0, 1.0)
            col = TRACE_CMAP(v)
            lw = 0.55 + 0.55 * v
            al = 0.65 + 0.35 * v
            ax_t.plot(t, Nmat[i], color=col, lw=lw, alpha=al, zorder=3 + v)

        # Vertical guide at peak pattern contrast
        t_pk = float(tr["t_peak_rel"])
        ax_t.axvline(t_pk, color=S.HUB, lw=0.60, ls=":", alpha=0.85, zorder=2)

        # Header & crisp annotations
        ax_t.text(0.50, 0.965, rf"$\theta = {tr['theta']:.5f} < \theta_H$", transform=ax_t.transAxes,
                  fontsize=5.4, ha="center", va="top", color=S.HUB,
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.92), zorder=20)
        note(ax_t, 5.0, 0.85, "Uniform", color=S.GRAY, ha="left", va="center", size=4.9, pad=0.25)
        note(ax_t, t_pk - 2.0, 0.56, f"Pattern\nforms\n(ptp={tr['max_ptp']:.2f})", color=S.HUB,
             ha="center", va="center", size=4.9, pad=0.35, alpha=0.90)
        note(ax_t, 170.0, 0.22, "Collapses", color=S.LEAF, ha="right", va="center", size=4.9, pad=0.25, alpha=0.94)

        # Transient peak-pattern network glyph (same shared POP scale NMAX_GLYPH = 2.6)
        if glyph_xy is not None:
            add_glyph(fig, ax_t, (t_pk, float(tr["max_N"])), glyph_xy, tr["N_at_peak"],
                      g["adjacency"], g["coordinates"], w_in=glyph_w, h_in=glyph_h,
                      nmax=NMAX_GLYPH, edge_lw=edge_lw, edge_alpha=edge_alpha)

        S.ticks(ax_t, "x", [0, 50, 100, 150], ["0", "50", "100", "150"])
        S.ticks(ax_t, "y", [0, 0.5, 1.0, 1.5], ["", "", "", ""])
        ax_t.set_xlabel(r"Time $\Delta t$")
    else:
        ax_t.set_xlim(0.0, float(t[-1]))
        for i in range(M):
            ax_t.plot(t, Nmat[i], color=S.GRAY, lw=0.75, alpha=0.72, zorder=3)
        ax_t.plot(t, meanN, color=S.INK, lw=1.15, zorder=5)

        ax_t.text(0.50, 0.965, rf"$\theta = {tr['theta']:.3f} > \theta_H$", transform=ax_t.transAxes,
                  fontsize=5.5, ha="center", va="top", color=S.INK,
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.92), zorder=20)
        note(ax_t, float(t[-1]) * 0.54, 1.32, "Uniform\ncollapse\n(no pattern,\n" + r"$\mathrm{ptp}<0.01$)",
             color=S.GRAY, ha="center", va="center", size=5.1, pad=0.35)

        t_mid = float(tr["t_mid_rel"])
        y_mid = float(np.mean(tr["N_at_mid"]))
        if glyph_xy is not None:
            add_glyph(fig, ax_t, (t_mid, y_mid), glyph_xy, tr["N_at_mid"],
                      g["adjacency"], g["coordinates"], w_in=glyph_w, h_in=glyph_h,
                      nmax=NMAX_GLYPH, edge_lw=edge_lw, edge_alpha=edge_alpha)

        S.ticks(ax_t, "x", [0, 20, 40, 60], ["0", "20", "40", "60"])
        S.ticks(ax_t, "y", [0, 0.5, 1.0, 1.5, 2.0], ["", "", "", "", ""])
        ax_t.set_xlabel(r"Time $t$")


def draw_bridge(fig, ax_left, y_val, ax_right, color=S.HUB):
    """Draw a subtle horizontal dashed connector from right spine of ax_left to left spine of ax_right at data y_val."""
    p1 = fig.transFigure.inverted().transform(ax_left.transData.transform((ax_left.get_xlim()[1], y_val)))
    p2 = fig.transFigure.inverted().transform(ax_right.transData.transform((ax_right.get_xlim()[0], y_val)))
    fig.add_artist(mpl.lines.Line2D([p1[0], p2[0]], [p1[1], p2[1]], transform=fig.transFigure,
                                    color=color, lw=0.75, ls="--", zorder=30))


def render(out_dir: Path = DEFAULT_OUT_DIR):
    out_pdf = out_dir / "Figure_S7_fig6_bifurcations.pdf"
    out_png = out_dir / "Figure_S7_fig6_bifurcations.png"
    setup_style()
    data = json.load(open(DATA_PATH))["graphs"]

    W_mm, H_mm = 192.0, 160.0
    fig = plt.figure(figsize=(W_mm / 25.4, H_mm / 25.4), facecolor="white")

    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")

    top_card = FancyBboxPatch((0.010, 0.514), 0.980, 0.474, boxstyle="round,pad=0.0,rounding_size=0.014",
                              facecolor="#F1F5FA", edgecolor="none", zorder=0)
    bot_card = FancyBboxPatch((0.010, 0.056), 0.980, 0.444, boxstyle="round,pad=0.0,rounding_size=0.014",
                              facecolor="#FAF5ED", edgecolor="none", zorder=0)
    bg.add_patch(top_card)
    bg.add_patch(bot_card)

    bg.text(0.022, 0.976, r"Pattern formation without tipping evasion ($D_P < D_N < D_T$)",
            fontsize=8.2, weight="bold", color=S.INK, va="top", ha="left")
    bg.text(0.022, 0.488, r"Collapse despite stable postfold patterns ($D_T < D_N < D_P$)",
            fontsize=8.2, weight="bold", color=S.INK, va="top", ha="left")

    # Paired panel layout: left = bifurcation diagram (theta, <N>), right = forward patch trajectories N_i(t)
    h_top, y_top = 0.338, 0.574
    h_bot, y_bot = 0.314, 0.114
    w_bif, gap, w_tr = 0.274, 0.016, 0.135

    rects = {
        "a":   [0.060, y_top, w_bif, h_top],
        "a_t": [0.060 + w_bif + gap, y_top, w_tr, h_top],
        "b":   [0.553, y_top, w_bif, h_top],
        "b_t": [0.553 + w_bif + gap, y_top, w_tr, h_top],
        "c":   [0.060, y_bot, w_bif, h_bot],
        "c_t": [0.060 + w_bif + gap, y_bot, w_tr, h_bot],
        "d":   [0.553, y_bot, w_bif, h_bot],
        "d_t": [0.553 + w_bif + gap, y_bot, w_tr, h_bot],
    }

    # =========================================================================
    # Panel a: Path (M = 16), D_N = 0.37  [Bifurcation | Patch dynamics N_i(t)]
    # =========================================================================
    g = data["path16"]
    ax = fig.add_axes(rects["a"])
    ax.set_facecolor("white")
    ax.set_xlim(0.962, 1.0055)
    ax.set_ylim(0.0, 1.54)

    thT, nT = g["onsets"][0][0], g["onsets"][0][2]
    pts_end = g["branches"]["end_peak"]["points"]
    pts_two = g["branches"]["two_peak"]["points"]
    p_end_fold = max([p for p in pts_end if p["stable"]], key=lambda p: p["theta"])
    p_two_fold = max([p for p in pts_two if p["stable"]], key=lambda p: p["theta"])

    # Shade fold-to-onset gap where NO stable patterned equilibrium exists
    ax.axvspan(p_end_fold["theta"], thT, color=GAP_COL, alpha=0.48, zorder=0)

    plot_homogeneous(ax, g["homogeneous_upper"], g["homogeneous_lower"], theta_T=thT)
    tu = np.array([p["theta"] for p in g["homogeneous_upper"]])
    yu = np.array([p["meanN"] for p in g["homogeneous_upper"]])
    m_fwd = (tu >= 0.960) & (tu <= thT)
    ax.plot(tu[m_fwd], yu[m_fwd], **ROUTE_HALO)
    ax.annotate("", xy=(thT, 0.04), xytext=(thT, nT - 0.03),
                arrowprops=dict(arrowstyle="-|>", lw=0.92, ls="--", color=S.HUB, mutation_scale=6.0, shrinkA=0, shrinkB=0), zorder=9)

    plot_branch_segments(ax, pts_end, RINGC, lw_st=1.08, lw_un=0.52, un_alpha=0.55)
    plot_branch_segments(ax, pts_two, TEAL, lw_st=1.08, lw_un=0.52, un_alpha=0.52)

    draw_marker(ax, thT, nT, "onset")
    draw_marker(ax, p_end_fold["theta"], p_end_fold["meanN"], "fold", edgecolor=RINGC)
    draw_marker(ax, p_two_fold["theta"], p_two_fold["meanN"], "fold", edgecolor=TEAL)

    ax.axvline(1.0, color=S.GRAY, lw=0.68, ls=S.REFERENCE, zorder=1)
    ax.text(1.0008, 0.05, r"$\theta_H$", fontsize=5.9, color=S.GRAY, ha="left", va="bottom")

    ax.text(0.845, 0.962, r"Path ($M=16$), $D_N=0.37$", transform=ax.transAxes, fontsize=6.3, ha="right", va="top", color=S.INK)
    ax.text(0.845, 0.878, r"$D_T \simeq 0.491,\ \theta_T=0.9998$", transform=ax.transAxes, fontsize=5.3, ha="right", va="top", color=S.HUB)
    note(ax, 0.9988, 0.44, "No stable\npattern\nat " + r"$\theta_T$", color="#9B302C", ha="right", va="center", size=4.9, pad=0.25, alpha=0.86)
    note(ax, 0.985, 0.058, r"End-peak fold ($0.996$)", color=RINGC, ha="center", va="center", size=5.2)
    note(ax, 0.9845, 0.77, "Two-peak\nbranch", color=TEAL, ha="center", va="center", size=5.1)
    note(ax, 0.9632, 0.65, "Front\nsnaking", color=RINGC, ha="left", va="center", size=5.1)

    p_u = dict(theta=0.9675, meanN=(1 + np.sqrt(1 - 0.9675**2)) / 0.9675, N=[1.29] * 16)
    p_g2 = pick_point(pts_two, 0.989, want_stable=True)
    p_g1 = pick_point(pts_end, 0.990, want_stable=True, target_meanN=0.18)
    add_glyph(fig, ax, (p_u["theta"], p_u["meanN"]), (0.9715, 1.44), p_u["N"], g["adjacency"], g["coordinates"], w_in=0.45, h_in=0.11)
    add_glyph(fig, ax, (p_g2["theta"], p_g2["meanN"]), (0.9885, 0.96), p_g2["N"], g["adjacency"], g["coordinates"], w_in=0.45, h_in=0.11)
    add_glyph(fig, ax, (p_g1["theta"], p_g1["meanN"]), (0.9870, 0.30), p_g1["N"], g["adjacency"], g["coordinates"], w_in=0.45, h_in=0.11)

    S.ticks(ax, "x", [0.97, 0.98, 0.99, 1.00], ["0.97", "0.98", "0.99", "1.00"])
    S.ticks(ax, "y", [0, 0.5, 1.0, 1.5], ["0", "0.5", "1.0", "1.5"])
    ax.set_xlabel(r"Mortality $\theta$")
    ax.set_ylabel(r"Mean $\langle N \rangle$ / patch $N_i$")

    ax_t = fig.add_axes(rects["a_t"])
    plot_trace_panel(fig, ax_t, g, ylim=(0.0, 1.54), is_pattern_collapse=True,
                     glyph_xy=(42.0, 1.29), glyph_w=0.43, glyph_h=0.11)
    draw_bridge(fig, ax, nT, ax_t, color=S.HUB)
    fig.text(rects["a"][0] - 0.040, rects["a"][1] + rects["a"][3] + 0.008, "a", fontsize=9.8, weight="bold", color=S.INK)
    fig.text(rects["a_t"][0] + rects["a_t"][2] * 0.5, rects["a_t"][1] + rects["a_t"][3] + 0.009,
             r"Patch dynamics $N_i(t)$", fontsize=5.7, ha="center", va="bottom", color=S.INK)

    # =========================================================================
    # Panel b: Cycle (M = 16), D_N = 0.37  [Bifurcation | Patch dynamics N_i(t)]
    # =========================================================================
    g = data["cycle16"]
    ax = fig.add_axes(rects["b"])
    ax.set_facecolor("white")
    ax.set_xlim(0.962, 1.0055)
    ax.set_ylim(0.0, 1.54)

    thT, nT = g["onsets"][0][0], g["onsets"][0][2]
    pts_c1 = g["branches"]["one_peak"]["points"]
    pts_c2 = g["branches"]["two_peak"]["points"]
    p_c1_fold = max([p for p in pts_c1 if p["stable"]], key=lambda p: p["theta"])
    p_c2_fold = max([p for p in pts_c2 if p["stable"]], key=lambda p: p["theta"])

    ax.axvspan(p_c1_fold["theta"], thT, color=GAP_COL, alpha=0.48, zorder=0)

    plot_homogeneous(ax, g["homogeneous_upper"], g["homogeneous_lower"], theta_T=thT)
    tu = np.array([p["theta"] for p in g["homogeneous_upper"]])
    yu = np.array([p["meanN"] for p in g["homogeneous_upper"]])
    m_fwd = (tu >= 0.960) & (tu <= thT)
    ax.plot(tu[m_fwd], yu[m_fwd], **ROUTE_HALO)
    ax.annotate("", xy=(thT, 0.04), xytext=(thT, nT - 0.03),
                arrowprops=dict(arrowstyle="-|>", lw=0.92, ls="--", color=S.HUB, mutation_scale=6.0, shrinkA=0, shrinkB=0), zorder=9)

    plot_branch_segments(ax, pts_c1, RINGC, lw_st=1.08, lw_un=0.52, un_alpha=0.55)
    plot_branch_segments(ax, pts_c2, TEAL, lw_st=1.08, lw_un=0.52, un_alpha=0.55)

    draw_marker(ax, thT, nT, "onset")
    draw_marker(ax, p_c1_fold["theta"], p_c1_fold["meanN"], "fold", edgecolor=RINGC)
    draw_marker(ax, p_c2_fold["theta"], p_c2_fold["meanN"], "fold", edgecolor=TEAL)

    ax.axvline(1.0, color=S.GRAY, lw=0.68, ls=S.REFERENCE, zorder=1)
    ax.text(1.0008, 0.05, r"$\theta_H$", fontsize=5.9, color=S.GRAY, ha="left", va="bottom")

    ax.text(0.845, 0.962, r"Cycle ($M=16$), $D_N=0.37$", transform=ax.transAxes, fontsize=6.3, ha="right", va="top", color=S.INK)
    ax.text(0.845, 0.878, r"$D_T \simeq 0.465,\ \theta_T=0.9999$", transform=ax.transAxes, fontsize=5.3, ha="right", va="top", color=S.HUB)
    note(ax, 0.9986, 0.45, "No stable\npattern\nat " + r"$\theta_T$", color="#9B302C", ha="right", va="center", size=4.9, pad=0.25, alpha=0.86)
    note(ax, 0.9865, 0.11, r"1-peak fold ($0.998$)", color=RINGC, ha="center", va="center", size=5.2)
    note(ax, 0.9808, 0.96, "2-peak\nbranch", color=TEAL, ha="center", va="center", size=5.1)
    note(ax, 0.9632, 0.65, "1-arc\nsnaking", color=RINGC, ha="left", va="center", size=5.1)

    p_u = dict(theta=0.9675, meanN=(1 + np.sqrt(1 - 0.9675**2)) / 0.9675, N=[1.29] * 16)
    p_g2 = pick_point(pts_c2, 0.989, want_stable=True)
    p_g1 = pick_point(pts_c1, 0.991, want_stable=True, target_meanN=0.33)
    add_glyph(fig, ax, (p_u["theta"], p_u["meanN"]), (0.9695, 1.43), p_u["N"], g["adjacency"], g["coordinates"], w_in=0.22)
    add_glyph(fig, ax, (p_g2["theta"], p_g2["meanN"]), (0.9890, 0.96), p_g2["N"], g["adjacency"], g["coordinates"], w_in=0.22)
    add_glyph(fig, ax, (p_g1["theta"], p_g1["meanN"]), (0.9838, 0.52), p_g1["N"], g["adjacency"], g["coordinates"], w_in=0.22)

    S.ticks(ax, "x", [0.97, 0.98, 0.99, 1.00], ["0.97", "0.98", "0.99", "1.00"])
    S.ticks(ax, "y", [0, 0.5, 1.0, 1.5], ["0", "0.5", "1.0", "1.5"])
    ax.set_xlabel(r"Mortality $\theta$")
    ax.set_ylabel(r"Mean $\langle N \rangle$ / patch $N_i$")

    ax_t = fig.add_axes(rects["b_t"])
    plot_trace_panel(fig, ax_t, g, ylim=(0.0, 1.54), is_pattern_collapse=True,
                     glyph_xy=(44.0, 1.28), glyph_w=0.23)
    draw_bridge(fig, ax, nT, ax_t, color=S.HUB)
    fig.text(rects["b"][0] - 0.040, rects["b"][1] + rects["b"][3] + 0.008, "b", fontsize=9.8, weight="bold", color=S.INK)
    fig.text(rects["b_t"][0] + rects["b_t"][2] * 0.5, rects["b_t"][1] + rects["b_t"][3] + 0.009,
             r"Patch dynamics $N_i(t)$", fontsize=5.7, ha="center", va="bottom", color=S.INK)

    # =========================================================================
    # Panel c: Star (M = 9), D_N = 0.35  [Bifurcation | Patch dynamics N_i(t)]
    # =========================================================================
    g = data["star9"]
    ax = fig.add_axes(rects["c"])
    ax.set_facecolor("white")
    ax.set_xlim(0.79, 1.095)
    ax.set_ylim(0.0, 2.18)

    plot_homogeneous(ax, g["homogeneous_upper"], g["homogeneous_lower"], theta_T=None)
    tu = np.array([p["theta"] for p in g["homogeneous_upper"]])
    yu = np.array([p["meanN"] for p in g["homogeneous_upper"]])
    m_fwd = tu >= 0.79
    ax.plot(tu[m_fwd], yu[m_fwd], **ROUTE_HALO)
    draw_marker(ax, 1.0, 1.0, "fold", edgecolor=S.INK)
    ax.annotate("", xy=(1.0, 0.04), xytext=(1.0, 0.96),
                arrowprops=dict(arrowstyle="-|>", lw=0.88, color=S.INK, mutation_scale=6.0, shrinkA=0, shrinkB=0), zorder=9)

    for bk, col in [("leaf_1", S.LEAF), ("leaf_2", S.HUB), ("leaf_3", TEAL)]:
        pts = g["branches"][bk]["points"]
        plot_branch_segments(ax, pts, col, lw_st=1.12, lw_un=0.58, un_alpha=0.58)
        pf = max([p for p in pts if p["stable"]], key=lambda p: p["theta"])
        draw_marker(ax, pf["theta"], pf["meanN"], "fold", edgecolor=col)

    ax.axvline(1.0, color=S.GRAY, lw=0.68, ls=S.REFERENCE, zorder=1)
    ax.text(1.003, 0.06, r"$\theta_H$", fontsize=5.9, color=S.GRAY, ha="left", va="bottom")

    ax.text(0.975, 0.962, r"Star ($M=9$), $D_N=0.35$", transform=ax.transAxes, fontsize=6.3, ha="right", va="top", color=S.INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=1.0), zorder=15)
    ax.text(0.975, 0.870, r"$D_T = 1/3 < D_N$ (no Turing)", transform=ax.transAxes, fontsize=5.3, ha="right", va="top", color=S.GRAY,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=1.0), zorder=15)
    note(ax, 0.985, 1.48, "Homogeneous\nfold, collapse", color=S.INK, ha="right", va="center", size=5.1)
    note(ax, 1.044, 0.20, "1 leaf\n(1.037)", color=S.LEAF, ha="left", va="center", size=5.0)
    note(ax, 1.023, 0.45, "2 leaves\n(1.017)", color=S.HUB, ha="left", va="center", size=5.0)
    note(ax, 1.013, 0.74, "3 leaves\n(1.006)", color=TEAL, ha="left", va="center", size=5.0)

    p_u = dict(theta=0.84, meanN=(1 + np.sqrt(1 - 0.84**2)) / 0.84, N=[1.84] * 9)
    p_s3 = pick_point(g["branches"]["leaf_3"]["points"], 0.985, want_stable=True, target_meanN=0.74)
    p_s2 = pick_point(g["branches"]["leaf_2"]["points"], 0.960, want_stable=True, target_meanN=0.58)
    p_s1 = pick_point(g["branches"]["leaf_1"]["points"], 1.026, want_stable=True, target_meanN=0.23)
    add_glyph(fig, ax, (p_u["theta"], p_u["meanN"]), (0.910, 1.92), p_u["N"], g["adjacency"], g["coordinates"], w_in=0.22)
    add_glyph(fig, ax, (p_s3["theta"], p_s3["meanN"]), (0.912, 1.15), p_s3["N"], g["adjacency"], g["coordinates"], w_in=0.22)
    add_glyph(fig, ax, (p_s2["theta"], p_s2["meanN"]), (0.846, 1.02), p_s2["N"], g["adjacency"], g["coordinates"], w_in=0.22)
    add_glyph(fig, ax, (p_s1["theta"], p_s1["meanN"]), (1.066, 1.22), p_s1["N"], g["adjacency"], g["coordinates"], w_in=0.22)

    S.ticks(ax, "x", [0.80, 0.85, 0.90, 0.95, 1.00, 1.05], ["0.80", "0.85", "0.90", "0.95", "1.00", "1.05"])
    S.ticks(ax, "y", [0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"])
    ax.set_xlabel(r"Mortality $\theta$")
    ax.set_ylabel(r"Mean $\langle N \rangle$ / patch $N_i$")

    ax_t = fig.add_axes(rects["c_t"])
    plot_trace_panel(fig, ax_t, g, ylim=(0.0, 2.18), is_pattern_collapse=False,
                     glyph_xy=(16.0, 0.42), glyph_w=0.22)
    draw_bridge(fig, ax, 1.0, ax_t, color=S.GRAY)
    fig.text(rects["c"][0] - 0.040, rects["c"][1] + rects["c"][3] + 0.008, "c", fontsize=9.8, weight="bold", color=S.INK)
    fig.text(rects["c_t"][0] + rects["c_t"][2] * 0.5, rects["c_t"][1] + rects["c_t"][3] + 0.009,
             r"Patch dynamics $N_i(t)$", fontsize=5.7, ha="center", va="bottom", color=S.INK)

    # =========================================================================
    # Panel d: Complete (M = 16), D_N = 0.10  [Bifurcation | Patch dynamics N_i(t)]
    # =========================================================================
    g = data["complete16"]
    ax = fig.add_axes(rects["d"])
    ax.set_facecolor("white")
    ax.set_xlim(0.79, 1.50)
    ax.set_ylim(0.0, 2.18)

    plot_homogeneous(ax, g["homogeneous_upper"], g["homogeneous_lower"], theta_T=None)
    tu = np.array([p["theta"] for p in g["homogeneous_upper"]])
    yu = np.array([p["meanN"] for p in g["homogeneous_upper"]])
    m_fwd = tu >= 0.79
    ax.plot(tu[m_fwd], yu[m_fwd], **ROUTE_HALO)
    draw_marker(ax, 1.0, 1.0, "fold", edgecolor=S.INK)
    ax.annotate("", xy=(1.0, 0.04), xytext=(1.0, 0.96),
                arrowprops=dict(arrowstyle="-|>", lw=0.88, color=S.INK, mutation_scale=6.0, shrinkA=0, shrinkB=0), zorder=9)

    pts_k = g["branches"]["single_peak"]["points"]
    plot_branch_segments(ax, pts_k, S.LEAF, lw_st=1.18, lw_un=0.70, un_alpha=0.72)

    st_k = [p for p in pts_k if p["stable"]]
    pf_k = max(st_k, key=lambda p: p["theta"])
    ph_k = min(st_k, key=lambda p: p["theta"])
    pw_k = pick_point(pts_k, 1.0993, want_stable=True)
    draw_marker(ax, pf_k["theta"], pf_k["meanN"], "fold", edgecolor=S.LEAF)
    draw_marker(ax, ph_k["theta"], ph_k["meanN"], "hopf")
    draw_marker(ax, pw_k["theta"], pw_k["meanN"], "witness")

    ax.axvline(1.0, color=S.GRAY, lw=0.68, ls=S.REFERENCE, zorder=1)
    ax.text(1.015, 0.06, r"$\theta_H$", fontsize=5.9, color=S.GRAY, ha="left", va="bottom")

    ax.text(0.975, 0.962, r"Complete ($M=16$), $D_N=0.10$", transform=ax.transAxes, fontsize=6.3, ha="right", va="top", color=S.INK)
    ax.text(0.975, 0.870, r"$D_T \simeq 0.056 < D_N$ (no Turing)", transform=ax.transAxes, fontsize=5.3, ha="right", va="top", color=S.GRAY)
    note(ax, 0.965, 1.48, "Homogeneous\nfold, collapse", color=S.INK, ha="right", va="center", size=5.1)
    note(ax, 1.25, 0.99, "Detached 1-peak\nisola (stable)", color=S.LEAF, ha="center", va="center", size=5.2)
    note(ax, 1.115, 1.29, "Hopf\n(1.087)", color=S.INK, ha="center", va="center", size=5.0)
    ax.annotate("", xy=(ph_k["theta"], ph_k["meanN"] + 0.05), xytext=(1.105, 1.15),
                arrowprops=dict(arrowstyle="-", lw=0.42, color=S.GRAY), zorder=8)
    note(ax, 1.432, 0.18, "Fold\n(1.436)", color=S.LEAF, ha="center", va="center", size=5.1)
    note(ax, 1.19, 0.16, "Unstable saddle\nseparatrix", color=UNST_COL, ha="center", va="center", size=5.0)

    p_u = dict(theta=0.84, meanN=(1 + np.sqrt(1 - 0.84**2)) / 0.84, N=[1.84] * 16)
    p_k1 = pick_point(pts_k, 1.26, want_stable=True)
    add_glyph(fig, ax, (p_u["theta"], p_u["meanN"]), (0.935, 1.92), p_u["N"], g["adjacency"], g["coordinates"], w_in=0.23, edge_lw=0.14, edge_alpha=0.24)
    add_glyph(fig, ax, (p_k1["theta"], p_k1["meanN"]), (1.36, 1.42), p_k1["N"], g["adjacency"], g["coordinates"], w_in=0.24, nmax=3.5, edge_lw=0.14, edge_alpha=0.24)

    S.ticks(ax, "x", [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4], ["0.8", "0.9", "1.0", "1.1", "1.2", "1.3", "1.4"])
    S.ticks(ax, "y", [0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"])
    ax.set_xlabel(r"Mortality $\theta$")
    ax.set_ylabel(r"Mean $\langle N \rangle$ / patch $N_i$")

    ax_t = fig.add_axes(rects["d_t"])
    plot_trace_panel(fig, ax_t, g, ylim=(0.0, 2.18), is_pattern_collapse=False,
                     glyph_xy=(16.0, 0.42), glyph_w=0.23, edge_lw=0.14, edge_alpha=0.24)
    draw_bridge(fig, ax, 1.0, ax_t, color=S.GRAY)
    fig.text(rects["d"][0] - 0.040, rects["d"][1] + rects["d"][3] + 0.008, "d", fontsize=9.8, weight="bold", color=S.INK)
    fig.text(rects["d_t"][0] + rects["d_t"][2] * 0.5, rects["d_t"][1] + rects["d_t"][3] + 0.009,
             r"Patch dynamics $N_i(t)$", fontsize=5.7, ha="center", va="bottom", color=S.INK)

    # =========================================================================
    # Shared footer legend + node density colorbar
    # =========================================================================
    leg_ax = fig.add_axes([0.008, 0.005, 0.805, 0.040])
    leg_ax.axis("off")
    handles = [
        mpl.lines.Line2D([], [], color=RINGC, lw=1.15, label="Stable pattern"),
        mpl.lines.Line2D([], [], color=S.GRAY, lw=1.15, label="Stable uniform"),
        mpl.lines.Line2D([], [], color=UNST_COL, lw=0.75, ls=S.UNSTABLE, label="Unstable"),
        mpl.lines.Line2D([], [], color=S.INK, lw=3.8, alpha=0.24, label="Forward route"),
        Patch(facecolor=PAT_SHADE, edgecolor="none", label="Transient pattern"),
        Patch(facecolor=GAP_COL, edgecolor="none", alpha=0.65, label="Fold–onset gap"),
        mpl.lines.Line2D([], [], marker="D", ls="none", ms=4.0, mfc="white", mec=S.HUB, mew=0.85, label=r"$\theta_T$"),
        mpl.lines.Line2D([], [], marker="o", ls="none", ms=4.0, mfc="white", mec=S.INK, mew=0.75, label="Fold"),
        mpl.lines.Line2D([], [], marker="s", ls="none", ms=3.5, mfc=S.INK, mec="white", mew=0.3, label="Hopf"),
        mpl.lines.Line2D([], [], marker="*", ls="none", ms=5.5, mfc=S.LEAF, mec="white", mew=0.3, label="Witness"),
    ]
    leg_ax.legend(handles=handles, loc="center left", ncol=10, frameon=False,
                  fontsize=5.15, handlelength=1.10, handletextpad=0.48, columnspacing=0.46)

    cax = fig.add_axes([0.855, 0.022, 0.125, 0.011])
    cb = plt.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, NMAX_GLYPH), cmap=POP),
                      cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.5)
    cb.set_ticks([0, 1.3, 2.6])
    cb.set_ticklabels(["0", "1.3", "2.6+"])
    cb.ax.tick_params(labelsize=5.2, length=1.6, pad=1.0, width=0.5)
    fig.text(0.848, 0.027, r"Node $N_i$", fontsize=5.3, ha="right", va="center", color=S.INK)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Rendered {out_pdf} and {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render Supplementary Figure S7.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    render(args.output_dir.resolve())
