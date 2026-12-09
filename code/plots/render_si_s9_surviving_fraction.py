import argparse
import csv
import io
import json
import sqlite3
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/plots"))
from export_panels import export_axes

# ==================== 1. UNIFIED MANUSCRIPT STYLE (clean_style.py) ====================
INK = "#252B30"
GRAY = "#7B858B"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 7.8,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

FAM_META = [
    ("BA",          "BA (M = 16)",            "#0072B2", "o", 16),
    ("ER",          "ER (M = 16)",            "#009E73", "^", 16),
    ("WS",          "WS (M = 16)",            "#56B4E9", "s", 16),
    ("RR",          "4-regular (M = 16)",     "#CC79A7", "D", 16),
    ("Lattice",     "Periodic grid (M = 16)", "#D55E00", "v", 16),
    ("LatticeOpen", "Open grid (M = 16)",     "#8C6D46", "P", 16),
    ("Empirical",   "River (M = 52)",         "#1A1A1A", "h", 52),
    ("RGG",         "Spatial RGG (M = 36)",   "#0E7C7B", "H", 36),
    ("Star",        "Star (M = 5)",           "#6C3483", "o", 5),
]

# ==================== 2. LOAD ALL 9 NETWORK DATASETS ====================
con = sqlite3.connect(str(ROOT / "data/catalog.sqlite"))
zf = zipfile.ZipFile(str(ROOT / "data/archives/selected_inputs.zip"))
mem = con.execute(
    "SELECT o.member FROM files f JOIN objects o ON f.sha256=o.sha256 "
    "WHERE f.source_path LIKE \"%nonlinear_exit_Dv1_20261008/analysis/HISTORY_ENDPOINTS.csv\""
).fetchone()[0]
rows_ens = [
    r for r in csv.DictReader(io.StringIO(zf.read(mem).decode("utf-8")))
    if r["has_pattern"] == "True" and r["endpoint_resolved"] == "True"
]

data_post = {f[0]: defaultdict(list) for f in FAM_META}
data_pre_loc = {f[0]: defaultdict(list) for f in FAM_META}

for r in rows_ens:
    fam = r["family"]
    if fam not in data_post:
        continue
    dn = float(r["Du"])
    M = float(r["N"])
    src_f = float(r["net_exporters"]) / M
    eff_f = float(r["effective_production_cores"]) / M
    th = float(r["last_living_theta"])
    if th > 1.0:
        data_post[fam][dn].append((src_f, eff_f))
    elif eff_f < 0.6:
        data_pre_loc[fam][dn].append((src_f, eff_f))

# Load 36-patch RGG
st = np.load(str(ROOT / "data/derived/rgg_paths/RGG_PATH_STATES.npz"), allow_pickle=True)
id_to_idx = {str(h): i for i, h in enumerate(st["ids"])}
with open(str(ROOT / "data/derived/rgg_paths/RGG_PATH_METRICS.csv")) as f:
    for r in csv.DictReader(f):
        if r["patterned"] not in ("True", "1", "true"):
            continue
        dn = float(r["DN"])
        th = float(r["theta_end"])
        src_f = float(r["last_source_count"]) / 36.0
        y = st["terminal"][id_to_idx[r["id"]]]
        N_vec, R_vec = y[:36], y[36:]
        q = R_vec * (N_vec ** 2)
        q_sum = float(np.sum(q))
        eff_cores = (q_sum ** 2) / float(np.sum(q ** 2)) if q_sum > 0 else 1.0
        eff_f = eff_cores / 36.0
        if th > 1.0:
            data_post["RGG"][dn].append((src_f, eff_f))
        elif eff_f < 0.6:
            data_pre_loc["RGG"][dn].append((src_f, eff_f))

# Load 5-patch Star (HISTORY_INPUTS.json)
A_star = np.zeros((5, 5), dtype=float)
A_star[0, 1:] = 1.0
A_star[1:, 0] = 1.0
L_star = np.diag(A_star.sum(axis=1)) - A_star
mem_star = con.execute(
    "SELECT o.member FROM files f JOIN objects o ON f.sha256=o.sha256 "
    "WHERE f.source_path LIKE '%HISTORY_INPUTS.json'"
).fetchone()[0]
star_data = json.loads(zf.read(mem_star).decode("utf-8"))

for sl in star_data["slices"]:
    dn = float(sl["DN"])
    for h in sl["histories"]:
        idx_last = int(h["last_equilibrium_index"])
        th_end = float(h["theta"][idx_last])
        state_vec = np.array(h["states"][idx_last], dtype=float)
        N_vec, R_vec = state_vec[:5], state_vec[5:]
        ns = int(np.sum((L_star @ N_vec) > 1e-8))
        src_f = ns / 5.0
        q = R_vec * (N_vec ** 2)
        q_sum = float(np.sum(q))
        eff_f = ((q_sum ** 2) / float(np.sum(q ** 2))) / 5.0 if q_sum > 0 else 1.0
        if th_end > 1.0:
            assert ns == 1, f"Unexpected multi-source on Star postfold: DN={dn}, ns={ns}"
            data_post["Star"][dn].append((src_f, eff_f))
        elif eff_f < 0.6:
            data_pre_loc["Star"][dn].append((src_f, eff_f))

# ==================== 3. PLOT 3x3 SMALL MULTIPLES ====================
fig = plt.figure(figsize=(7.6, 6.2), dpi=300)
gs = GridSpec(
    3, 3, figure=fig,
    left=0.082, right=0.985, top=0.885, bottom=0.075,
    wspace=0.38, hspace=0.38,
)

panel_letters = list("abcdefghi")

for idx, (fam, title, col, mk, M_val) in enumerate(FAM_META):
    row_i, col_i = divmod(idx, 3)
    ax = fig.add_subplot(gs[row_i, col_i])

    # Single-patch baseline 1/M
    inv_M = 1.0 / M_val
    ax.axhline(inv_M, color="#9BA5AC", lw=0.72, ls=":", zorder=1)

    post_dict = data_post[fam]
    dns_all = sorted(post_dict.keys())
    xs = np.array(dns_all)
    src_mean = np.array([np.mean([v[0] for v in post_dict[d]]) for d in dns_all])
    src_min = np.array([np.min([v[0] for v in post_dict[d]]) for d in dns_all])
    src_max = np.array([np.max([v[0] for v in post_dict[d]]) for d in dns_all])
    eff_mean = np.array([np.mean([v[1] for v in post_dict[d]]) for d in dns_all])

    ax.fill_between(xs, src_min, src_max, color=col, alpha=0.18, lw=0, zorder=2)
    ax.plot(xs, eff_mean, color="#59636A", lw=0.85, ls="--", zorder=3)

    if fam == "RGG":
        mark_idx = list(range(len(xs)))
    else:
        min_dx = 0.030 if fam == "Star" else 0.042
        mark_idx = [0]
        last_x = xs[0]
        for k_i in range(1, len(xs)):
            if xs[k_i] - last_x >= min_dx:
                mark_idx.append(k_i)
                last_x = xs[k_i]
        if (len(xs) - 1) not in mark_idx:
            mark_idx.append(len(xs) - 1)

    ax.plot(
        xs, src_mean, color=col, lw=1.25, marker=mk, markevery=mark_idx,
        ms=3.1, mfc="white", mec=col, mew=0.75, zorder=4,
    )

    pre_dict = data_pre_loc[fam]
    if pre_dict:
        pre_dns = sorted(pre_dict.keys())
        pre_ys = [np.mean([v[0] for v in pre_dict[d]]) for d in pre_dns]
        ax.scatter(
            pre_dns, pre_ys, marker="*", s=44, color="#BF4054",
            edgecolor=INK, lw=0.35, zorder=6,
        )

    all_post_vals = [v[0] for d in post_dict for v in post_dict[d]]
    n_post = len(all_post_vals)
    n_single = sum(1 for v in all_post_vals if abs(v - inv_M) < 1e-6)
    pct_single = 100.0 * n_single / max(n_post, 1)

    ax.set_xlim(-0.015, 0.425)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4"])

    if M_val in (16, 5):
        ax.set_ylim(0.0, 0.53)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    else:
        ax.set_ylim(0.0, 0.135)
        ax.set_yticks([0.0, 0.04, 0.08, 0.12])

    ax.set_title(title, fontsize=7.6, pad=4.5, color=col if fam != "Empirical" else INK, fontweight="bold")
    ax.text(-0.20, 1.055, panel_letters[idx], transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", color=INK, va="bottom", ha="left")

    badge = f"Postfold single:\n{pct_single:.1f}% ({n_single}/{n_post})"
    ax.text(
        0.045, 0.94, badge, transform=ax.transAxes, va="top", ha="left",
        fontsize=5.6, color="#3A434A", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D8E0E5", lw=0.45, alpha=0.92),
    )

    y_lbl_offset = 0.017 if M_val in (16, 5) else 0.0055
    x_lbl = 0.018 if fam == "WS" else 0.015
    ax.text(x_lbl, inv_M + y_lbl_offset, f"1/{M_val}", fontsize=5.7, color="#6C7780")

    if row_i == 2:
        ax.set_xlabel(r"Population dispersal $D_N$", fontsize=7.4, labelpad=2.5)
    # y-label on left column (a, d, g) AND on Panel i (returns to 0..0.53 scale)
    if col_i == 0 or fam == "Star":
        ax.set_ylabel(r"Surviving patch fraction ($n_s / M$)", fontsize=7.2, labelpad=2.0)

# Unified top legend
h_line_leg = plt.Line2D([0], [0], color=INK, lw=1.25, marker="o", ms=3.2, mfc="white", mec=INK, mew=0.75)
h_band_leg = plt.Rectangle((0, 0), 1, 1, facecolor="#8899A6", alpha=0.28, edgecolor="none")
h_eff_leg = plt.Line2D([0], [0], color="#59636A", lw=0.9, ls="--")
h_ref_leg = plt.Line2D([0], [0], color="#9BA5AC", lw=0.8, ls=":")
h_pre_leg = plt.Line2D([0], [0], color="none", marker="*", ms=7.2, mfc="#BF4054", mec=INK, mew=0.35)

fig.legend(
    [h_line_leg, h_band_leg, h_eff_leg, h_ref_leg, h_pre_leg],
    [
        r"Mean surviving source fraction ($n_s / M$)",
        "Min–max range",
        r"Effective production fraction ($M_{\mathrm{eff}} / M$)",
        r"Single patch ($1/M$)",
        r"Localized prefold collapse ($\theta_{\mathrm{end}} \leq \theta_H$)",
    ],
    loc="upper center", bbox_to_anchor=(0.53, 0.99),
    ncol=3, frameon=False, fontsize=6.6, handlelength=1.8, columnspacing=1.25, labelspacing=0.35,
)

parser = argparse.ArgumentParser(description="Render Supplementary " + "Figure_S9")
parser.add_argument("--output-dir", type=Path, default=ROOT / "output/supplementary")
args = parser.parse_args()
fig_base = args.output_dir.resolve()
fig_sub = fig_base / "Figure_S9"
fig_sub.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png", "svg"):
    fig.savefig(fig_base / f"Figure_S9.{ext}", dpi=300)
    fig.savefig(fig_sub / f"Figure_S9.{ext}", dpi=300)
export_axes(fig, fig_base, "Figure_S9")
print(f"SAVED: {fig_base}/Figure_S9 + panels")
