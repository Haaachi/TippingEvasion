"""Render Supplementary Figure S4: Fold-gap orientation reversal and degree scaling on stars.

Matches the visual language of Supplementary Figure S3 and Main Text Figure 4:
- Boxed axes with inward ticks on all four sides, Arial font, STIX mathtext
- Shared semantic palette: HUB purple (#6C3483), LEAF crimson (#BF4054),
  TEAL (#2E7D6B), STEEL (#2F6F9F), BROWN (#A65628), UNST_COL (#6C757D)
- All curves are exact full-system continuation / analytical formulas from
  data/derived/manuscript_theory/STAR_ORIENTATION_REVERSAL.json.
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
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/derived/manuscript_theory/STAR_ORIENTATION_REVERSAL.json"
DEFAULT_OUT_DIR = ROOT / "output/supplementary"

S = types.ModuleType("style")
sp = ROOT / "code/plots/clean_style.py"
exec(compile(sp.read_text().replace("from package_paths import WORK, FIGURE_WORK\n", ""), str(sp), "exec"), S.__dict__)

TEAL = "#2E7D6B"
STEEL = "#2F6F9F"
BROWN = "#A65628"
UNST_COL = "#6C757D"
GAP_SHADE = "#F7DFDD"
WEDGE_SHADE = "#F8D8DE"
LAV_SHADE = "#EFE8F5"
ROSE_SHADE = "#FBF0F2"
ROUTE_HALO = dict(color=S.INK, alpha=0.19, lw=4.0, solid_capstyle="round", solid_joinstyle="round", zorder=2)


def setup_style():
    S.apply()
    mpl.rcParams.update({
        "font.family": "Arial",
        "mathtext.fontset": "stix",
        "font.size": 7.4,
        "axes.labelsize": 7.8,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.3,
        "axes.linewidth": 0.68,
        "xtick.major.width": 0.68,
        "ytick.major.width": 0.68,
        "xtick.minor.width": 0.48,
        "ytick.minor.width": 0.48,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "axes.labelpad": 3.0,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
    })


def plot_segmented(ax, pts, stable_color, lw_st=1.45, lw_un=0.80, z_st=5, z_un=3, use_full=True):
    th = np.array([p["theta"] for p in pts])
    nh = np.array([p["N_h"] for p in pts])
    key = "max_Re_full" if use_full else "max_Re_red"
    st = np.array([p[key] < 0.0 for p in pts])
    if len(th) < 2:
        return
    seg_st = st[:-1] & st[1:]
    cuts = np.r_[0, np.flatnonzero(np.diff(seg_st.astype(int)) != 0) + 1, len(seg_st)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        tt = th[a : b + 1]
        yy = nh[a : b + 1]
        if seg_st[a]:
            ax.plot(tt, yy, color=stable_color, lw=lw_st, zorder=z_st, solid_capstyle="round")
        else:
            ax.plot(tt, yy, color=UNST_COL, lw=lw_un, ls=S.UNSTABLE, alpha=0.72, zorder=z_un)


def fold_marker(ax, x, y, edge=S.INK, size=20, z=9):
    ax.scatter([x], [y], s=size, marker="o", facecolor="white", edgecolor=edge, lw=0.95, zorder=z)


def main(out_dir: Path = DEFAULT_OUT_DIR):
    out_pdf = out_dir / "Figure_S4_star_orientation_scaling.pdf"
    out_png = out_dir / "Figure_S4_star_orientation_scaling.png"
    setup_style()
    data = json.loads(DATA_PATH.read_text())

    fig = plt.figure(figsize=(182 / 25.4, 118 / 25.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Explicit panel boxes matching Figure S3 visual rhythm with aligned column spines
    # [left, bottom, width, height]
    ax_a = fig.add_axes([0.075, 0.565, 0.365, 0.355])
    ax_b = fig.add_axes([0.575, 0.565, 0.385, 0.355])
    ax_c = fig.add_axes([0.075, 0.095, 0.365, 0.355])
    ax_d = fig.add_axes([0.575, 0.095, 0.385, 0.355])

    # =========================================================================
    # PANEL a: Hub resource buffering reverses quadratic curvature A(k)
    # =========================================================================
    sw = data["continuous_sweep"]
    ks = np.array([r["k"] for r in sw])
    A_tot = np.array([r["A"] for r in sw])
    A_allee = np.array([r["A_hub_allee"] for r in sw])
    A_res = np.array([r["A_hub_res"] for r in sw])
    A_leaf = np.array([r["A_high_leaves"] + r["A_low_leaf"] for r in sw])
    drawdown = np.array([r["drawdown_ratio"] for r in sw])
    k_rev = float(data["k_rev"])

    ax_a.axvspan(3.0, k_rev, color=LAV_SHADE, alpha=0.55, zorder=0)
    ax_a.axvspan(k_rev, 15.0, color=ROSE_SHADE, alpha=0.55, zorder=0)
    ax_a.axhline(0.0, color=S.LIGHT, lw=0.75, zorder=1)
    ax_a.axvline(k_rev, color=S.GRAY, lw=0.80, ls=S.GUIDE, zorder=2)

    l1, = ax_a.plot(ks, A_allee, color=TEAL, lw=1.35, label=r"$A_{\mathrm{hub}}^{\mathrm{Allee}}$ (facilitation)", zorder=4)
    l2, = ax_a.plot(ks, A_res, color=S.LEAF, lw=1.35, label=r"$A_{\mathrm{hub}}^{\mathrm{res}}$ (depletion)", zorder=4)
    l3, = ax_a.plot(ks, A_tot, color=S.HUB, lw=1.90, label=r"Total $A(k)=p^{\mathsf{T}}\mathcal{F}_{xx}[\xi,\xi]$", zorder=6)
    l4, = ax_a.plot(ks, A_leaf, color=UNST_COL, lw=0.90, ls=(0, (2.2, 1.8)), label=r"Leaf sum $A_H+A_L$", zorder=3)

    # Mark exact sign-reversal crossing A(k_rev) = 0
    ax_a.scatter([k_rev], [0.0], s=32, marker="o", facecolor="white", edgecolor=S.HUB, lw=1.15, zorder=8)

    # Twin axis: hub resource drawdown -xi_{R,h}/xi_{N,h}
    ax_a2 = ax_a.twinx()
    l5, = ax_a2.plot(ks, drawdown, color=BROWN, lw=1.25, ls=(0, (4, 1.8)), label=r"Hub drawdown $-\xi_{R,h}/\xi_{N,h}$", zorder=5)
    ax_a2.set_ylim(0.0, 0.48)
    ax_a2.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_a2.set_yticklabels(["0", "0.1", "0.2", "0.3", "0.4"])
    ax_a2.tick_params(axis="y", colors=BROWN, direction="in", width=0.68, length=2.6)
    ax_a2.set_ylabel(r"Hub drawdown $-\xi_{R,h}/\xi_{N,h}$", color=BROWN, labelpad=3.2)
    ax_a2.spines["right"].set_color(BROWN)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["left"].set_visible(False)
    ax_a2.spines["bottom"].set_visible(False)

    ax_a.set_xlim(3.0, 15.0)
    ax_a.set_ylim(-1.12, 1.28)
    S.ticks(ax_a, "x", [3, 5, 7, 9, 11, 13, 15], minor=[4, 6, 8, 10, 12, 14])
    S.ticks(ax_a, "y", [-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_a.tick_params(axis="y", right=False)  # right ticks owned by ax_a2
    ax_a.set_xlabel(r"Hub degree $k$")
    ax_a.set_ylabel(r"Morse curvature $A$ and terms")
    ax_a.set_title("Hub resource buffering reverses curvature", pad=5.0)

    # Regime tags at top of panel a
    ax_a.text(4.85, 1.15, r"$A<0,\ \alpha>0$", fontsize=6.4, color=S.HUB, ha="center", va="center", weight="bold")
    ax_a.text(11.1, 1.15, r"$A>0,\ \alpha<0$", fontsize=6.4, color=S.LEAF, ha="center", va="center", weight="bold")
    ax_a.annotate(
        r"$k_{\mathrm{rev}}\simeq 6.84$",
        xy=(k_rev, 0.0),
        xytext=(7.75, -0.34),
        fontsize=6.4,
        color=S.INK,
        ha="left",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88),
        arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=0.65, shrinkA=1.5, shrinkB=3.0),
        zorder=10,
    )

    # Direct labels placed in open white regions with zero curve crossings
    ax_a.text(14.65, 0.94, r"$A_{\mathrm{hub}}^{\mathrm{Allee}}$", fontsize=6.4, color=TEAL, ha="right", va="top")
    ax_a.text(14.65, 0.44, r"Total $A(k)$", fontsize=6.5, color=S.HUB, ha="right", va="bottom", weight="bold")
    ax_a.text(14.65, -0.055, r"$A_H+A_L$", fontsize=6.1, color=UNST_COL, ha="right", va="top")
    ax_a.text(14.65, -0.74, r"$A_{\mathrm{hub}}^{\mathrm{res}}$", fontsize=6.4, color=S.LEAF, ha="right", va="top")
    ax_a2.text(14.65, 0.145, r"$-\xi_{R,h}/\xi_{N,h}$", fontsize=6.3, color=BROWN, ha="right", va="bottom")

    # =========================================================================
    # PANEL b: Reversed fold gap at k=15, D_N < D_A
    # =========================================================================
    sec15 = data["sections"]["k15"]
    tA15 = float(sec15["organizer"]["theta_A"])
    dA15 = float(sec15["organizer"]["D_A"])
    nhA15 = float(sec15["organizer"]["state"][0])

    bel = sec15["below"]
    c_in_b = [c for c in bel["components"] if c["seed_name"] == "incoming"][0]
    c_pt_b = [c for c in bel["components"] if c["seed_name"] != "incoming"][0]

    # Identify the two Morse-gap folds:
    # c_in_b has right_fold (theta_- ~ 0.9137, Nh=1.94) and left_fold (theta ~ 0.9095, Nh=2.42)
    f_r = [f for f in c_in_b["folds"] if f["kind"] == "right_fold"][0]
    f_l_hub = [f for f in c_in_b["folds"] if f["kind"] == "left_fold"][0]
    f_l_leaf = [f for f in c_pt_b["folds"] if f["kind"] == "left_fold"][0]

    # Shade Morse fold gap between theta_- and theta_+
    ax_b.axvspan(f_r["theta"], f_l_leaf["theta"], color=GAP_SHADE, alpha=0.65, zorder=0)
    ax_b.axvline(tA15, color=S.GRAY, lw=0.72, ls=S.REFERENCE, zorder=1)

    # Forward-route halo along incoming stable segment -> vertical jump -> upper hub stable segment
    pts_in_b = c_in_b["points"]
    # Split c_in_b at its two folds:
    idx_fr = int(np.argmin([abs(p["theta"] - f_r["theta"]) + abs(p["N_h"] - f_r["N_h"]) for p in pts_in_b]))
    idx_fl = int(np.argmin([abs(p["theta"] - f_l_hub["theta"]) + abs(p["N_h"] - f_l_hub["N_h"]) for p in pts_in_b]))
    # Ensure ordering: incoming is the lower-N_h end, upper hub is the higher-N_h end
    if pts_in_b[0]["N_h"] > pts_in_b[-1]["N_h"]:
        pts_in_b = list(reversed(pts_in_b))
        idx_fr = len(pts_in_b) - 1 - idx_fr
        idx_fl = len(pts_in_b) - 1 - idx_fl

    in_seg = pts_in_b[: idx_fr + 1]
    mid_seg = pts_in_b[idx_fr : idx_fl + 1]
    hub_seg = pts_in_b[idx_fl:]

    # Find point on upper hub branch directly above f_r["theta"] for the vertical jump arrow
    idx_land = int(np.argmin([abs(p["theta"] - f_r["theta"]) for p in hub_seg]))
    nh_land = hub_seg[idx_land]["N_h"]

    # Plot route halo
    ax_b.plot([p["theta"] for p in in_seg], [p["N_h"] for p in in_seg], **ROUTE_HALO)
    ax_b.plot([p["theta"] for p in hub_seg[idx_land:]], [p["N_h"] for p in hub_seg[idx_land:]], **ROUTE_HALO)

    # Plot actual branches
    plot_segmented(ax_b, in_seg, S.INK, lw_st=1.45, z_st=5)
    plot_segmented(ax_b, mid_seg, UNST_COL, lw_st=0.80, lw_un=0.80, z_un=3)
    plot_segmented(ax_b, hub_seg, S.HUB, lw_st=1.60, z_st=6)
    plot_segmented(ax_b, c_pt_b["points"], S.LEAF, lw_st=1.50, z_st=5)

    # Vertical jump arrow onto stable hub branch at right fold theta_-
    ax_b.annotate(
        "",
        xy=(f_r["theta"], nh_land - 0.04),
        xytext=(f_r["theta"], f_r["N_h"] + 0.05),
        arrowprops=dict(arrowstyle="-|>", color=S.HUB, lw=1.35, mutation_scale=9.5),
        zorder=8,
    )
    fold_marker(ax_b, f_r["theta"], f_r["N_h"], edge=S.INK)
    fold_marker(ax_b, f_l_hub["theta"], f_l_hub["N_h"], edge=S.HUB)
    fold_marker(ax_b, f_l_leaf["theta"], f_l_leaf["N_h"], edge=S.LEAF)

    # Horizontal fold-gap bracket between theta_- and theta_+
    y_br = 1.98
    ax_b.annotate(
        "",
        xy=(f_l_leaf["theta"], y_br),
        xytext=(f_r["theta"], y_br),
        arrowprops=dict(arrowstyle="<->", color=S.LEAF, lw=0.85, shrinkA=1.0, shrinkB=1.0),
        zorder=9,
    )
    ax_b.text(
        0.5 * (f_r["theta"] + f_l_leaf["theta"]),
        y_br + 0.09,
        r"Fold gap ($\Delta\theta\propto\sqrt{|\alpha(D_N-D_A)|}$)",
        fontsize=6.0,
        color=S.LEAF,
        ha="center",
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.92),
        zorder=10,
    )

    ax_b.set_xlim(0.896, 0.974)
    ax_b.set_ylim(1.12, 3.45)
    S.ticks(ax_b, "x", [0.90, 0.92, 0.94, 0.96])
    S.ticks(ax_b, "y", [1.5, 2.0, 2.5, 3.0])
    ax_b.set_xlabel(r"Mortality $\theta$")
    ax_b.set_ylabel(r"Hub density $N_h$")
    ax_b.set_title(r"16-patch star ($k=15$), $D_N=0.0541 < D_A$", pad=5.0)

    ax_b.text(0.899, 1.72, "Incoming", fontsize=6.4, color=S.INK, ha="left", va="top")
    ax_b.text(f_r["theta"] - 0.001, f_r["N_h"] - 0.12, r"$\theta_-$", fontsize=6.3, color=S.INK, ha="right", va="top")
    ax_b.text(f_l_leaf["theta"] - 0.001, f_l_leaf["N_h"] - 0.11, r"$\theta_+$", fontsize=6.3, color=S.LEAF, ha="right", va="top")
    ax_b.text(0.939, 3.16, "Hub branch\n(selected via jump)", fontsize=6.3, color=S.HUB, ha="left", va="top", weight="bold")
    ax_b.text(0.916, 2.46, "Jump\nto hub", fontsize=6.1, color=S.HUB, ha="left", va="center",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88))
    ax_b.text(0.972, 1.62, "Detached leaf\nbranch", fontsize=6.1, color=S.LEAF, ha="right", va="bottom")
    ax_b.text(tA15 + 0.0012, 1.18, r"$\theta_A$", fontsize=6.5, color=S.GRAY, ha="left", va="bottom")

    # =========================================================================
    # PANEL c: Smooth leaf entry at k=15, D_N > D_A
    # =========================================================================
    abv = sec15["above"]
    c_in_a = [c for c in abv["components"] if c["seed_name"] == "incoming"][0]
    c_pt_a = [c for c in abv["components"] if c["seed_name"] != "incoming"][0]
    f_hub_a = [f for f in c_pt_a["folds"] if f["kind"] == "left_fold"][0]

    ax_c.axvline(tA15, color=S.GRAY, lw=0.72, ls=S.REFERENCE, zorder=1)
    ax_c.scatter([tA15], [nhA15], s=18, marker="+", color=S.GRAY, lw=0.8, zorder=2)

    # Route halo along smooth incoming -> leaf curve
    pts_in_a = c_in_a["points"]
    ax_c.plot([p["theta"] for p in pts_in_a], [p["N_h"] for p in pts_in_a], **ROUTE_HALO)
    plot_segmented(ax_c, pts_in_a, S.LEAF, lw_st=1.55, z_st=6)
    plot_segmented(ax_c, c_pt_a["points"], S.HUB, lw_st=1.55, z_st=5)
    fold_marker(ax_c, f_hub_a["theta"], f_hub_a["N_h"], edge=S.HUB)

    # Small directional arrow along smooth incoming -> leaf route
    mid_i = len(pts_in_a) // 2
    ax_c.annotate(
        "",
        xy=(pts_in_a[mid_i + 18]["theta"], pts_in_a[mid_i + 18]["N_h"]),
        xytext=(pts_in_a[mid_i - 18]["theta"], pts_in_a[mid_i - 18]["N_h"]),
        arrowprops=dict(arrowstyle="-|>", color=S.LEAF, lw=1.2, mutation_scale=9.0),
        zorder=8,
    )

    ax_c.set_xlim(0.896, 0.974)
    ax_c.set_ylim(1.12, 3.45)
    S.ticks(ax_c, "x", [0.90, 0.92, 0.94, 0.96])
    S.ticks(ax_c, "y", [1.5, 2.0, 2.5, 3.0])
    ax_c.set_xlabel(r"Mortality $\theta$")
    ax_c.set_ylabel(r"Hub density $N_h$")
    ax_c.set_title(r"16-patch star ($k=15$), $D_N=0.0555 > D_A$", pad=5.0)

    ax_c.text(0.939, 3.10, "Detached hub branch\n(inaccessible)", fontsize=6.3, color=S.HUB, ha="left", va="top", weight="bold")
    ax_c.text(0.955, 2.02, "Unstable separatrix", fontsize=6.0, color=UNST_COL, ha="center", va="bottom", rotation=-13)
    ax_c.text(0.901, 1.48, "Smooth incoming\n→ leaf route", fontsize=6.3, color=S.LEAF, ha="left", va="top", weight="bold")
    ax_c.text(0.900, 2.03, "No fold gap\n(smooth)", fontsize=6.1, color=S.INK, ha="left", va="bottom",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))
    ax_c.text(tA15 + 0.0012, 1.18, r"$\theta_A$", fontsize=6.5, color=S.GRAY, ha="left", va="bottom")

    # =========================================================================
    # PANEL d: Exact star degree scaling across k = 3..100 (log-log)
    # =========================================================================
    sc = data["scaling"]
    k_all = np.array([r["k"] for r in sc], float)
    dx_all = np.array([r["D_times"] for r in sc], float)
    da_all = np.array([r["D_A"] for r in sc], float)
    dcl_all = np.array([r["D_C_lin"] for r in sc], float)
    asymp_half = np.array([r["asymptote_inv_sqrt2k"] for r in sc], float)

    k_stab = np.array([r["k"] for r in sc if r["D_C_stab"] is not None], float)
    dc_stab = np.array([r["D_C_stab"] for r in sc if r["D_C_stab"] is not None], float)
    da_stab = np.array([r["D_A"] for r in sc if r["D_C_stab"] is not None], float)

    k_fold = np.array([r["k"] for r in sc if r["D_C_fold"] is not None], float)
    dc_fold = np.array([r["D_C_fold"] for r in sc if r["D_C_fold"] is not None], float)

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")

    # Shade inaccessible-hub wedge between D_A and D_C_stab (k=3..30) and extend subtly using D_C_lin
    ax_d.fill_between(k_stab, da_stab, dc_stab, color=WEDGE_SHADE, alpha=0.62, zorder=1)
    mask_ext = k_all >= 30.0
    ax_d.fill_between(k_all[mask_ext], da_all[mask_ext], dcl_all[mask_ext], color=WEDGE_SHADE, alpha=0.25, zorder=1)

    # Mark Fig. 4f range (k=3..8) subtly at bottom and k=15 vertical guide
    ax_d.axvline(15.0, color=S.LIGHT, lw=0.70, ls=(0, (2, 2)), zorder=1)

    # Plot curves
    ax_d.plot(k_all, asymp_half, color=S.GRAY, lw=0.85, ls=(0, (1.5, 1.5)), label=r"Large-$k$ asymptote $(2k)^{-1/2}$", zorder=2)
    ax_d.plot(k_all, dcl_all, color=TEAL, lw=1.15, ls=S.GUIDE, label=r"$D_C^{\mathrm{lin}}(k)$ (linearized)", zorder=4)
    ax_d.plot(k_stab, dc_stab, color=TEAL, lw=1.65, label=r"$D_C(k)$ (full system)", zorder=5)
    ax_d.scatter(k_stab[::2], dc_stab[::2], s=14, marker="o", facecolor="white", edgecolor=TEAL, lw=0.85, zorder=6)

    ax_d.plot(k_all, da_all, color=S.HUB, lw=1.75, label=r"$D_A(k)$ (Morse continuation)", zorder=6)
    ax_d.scatter(k_all[[0, 1, 3, 5, 12, 15, 17, 19, 22]], da_all[[0, 1, 3, 5, 12, 15, 17, 19, 22]],
                 s=15, marker="s", facecolor="white", edgecolor=S.HUB, lw=0.85, zorder=7)
    ax_d.plot(k_all, dx_all, color=STEEL, lw=1.10, ls=S.GUIDE, label=r"$D_\times(k)=O(k^{-1})$ (onset switch)", zorder=4)

    ax_d.set_xlim(2.7, 115.0)
    ax_d.set_ylim(0.0075, 0.48)
    ax_d.xaxis.set_major_locator(FixedLocator([3, 5, 8, 15, 30, 50, 100]))
    ax_d.xaxis.set_major_formatter(FixedFormatter(["3", "5", "8", "15", "30", "50", "100"]))
    ax_d.xaxis.set_minor_locator(NullLocator())
    ax_d.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2, 0.4]))
    ax_d.yaxis.set_major_formatter(FixedFormatter(["0.01", "0.02", "0.05", "0.1", "0.2", "0.4"]))
    ax_d.yaxis.set_minor_locator(NullLocator())
    ax_d.yaxis.set_minor_formatter(NullFormatter())
    ax_d.set_xlabel(r"Hub degree $k$ (log scale)")
    ax_d.set_ylabel(r"Dispersal threshold $D_N$ (log scale)")
    ax_d.set_title(r"Degree scaling across stars ($k=3$ to $100$)", pad=5.0)

    # Clean direct annotations inside panel d
    ax_d.text(50.0, 0.043, "Inaccessible-hub\nwedge\n" + r"($D_A<D_N<D_C$)", fontsize=6.0, color=S.LEAF, ha="center", va="center", weight="bold")
    ax_d.text(16.2, 0.36, r"$k=15$", fontsize=6.0, color=S.GRAY, ha="left", va="top")

    # Slope labels near reference curves
    ax_d.text(62.0, 0.105, r"$(2k)^{-1/2}$", fontsize=6.1, color=S.GRAY, ha="center", va="bottom", rotation=-13)
    ax_d.text(44.0, 0.0140, r"$O(k^{-1})$", fontsize=6.1, color=STEEL, ha="center", va="top", rotation=-26)

    # Compact legend in lower-left open triangle of log-log plot
    leg = ax_d.legend(
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        fontsize=5.8,
        handlelength=1.8,
        labelspacing=0.22,
        borderpad=0.25,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.88,
    )
    leg.set_zorder(12)

    # Panel letters matching Figure S3 positioning
    for ax, ch, dx in [(ax_a, "a", -0.175), (ax_b, "b", -0.135), (ax_c, "c", -0.165), (ax_d, "d", -0.135)]:
        ax.text(dx, 1.03, ch, transform=ax.transAxes, weight="bold", size=10.5, va="bottom", ha="left", color=S.INK)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render Supplementary Figure S4.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    main(args.output_dir.resolve())
