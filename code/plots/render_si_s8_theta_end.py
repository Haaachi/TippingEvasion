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

# Shared 3x3 panel order: Row 1 (heterogeneous M=16), Row 2 (regular/grid M=16), Row 3 (River, RGG, Star)
NET_META = [
    ("BA",          "net_6ccf2e2193b61a55826d", "BA (M = 16)",            "#0072B2", "o", "k = 5–12"),
    ("ER",          "net_4019c73c5d4325383b77", "ER (M = 16)",            "#009E73", "^", "k = 2–6"),
    ("WS",          "net_28c7907ba27eb9772663", "WS (M = 16)",            "#56B4E9", "s", "k = 2–7"),
    ("RR",          "net_078c1eed775e04889f76", "4-regular (M = 16)",     "#CC79A7", "D", "k = 4"),
    ("Lattice",     "net_6002b6913fe0810af450", "Periodic grid (M = 16)", "#D55E00", "v", "k = 4"),
    ("LatticeOpen", "net_4c3e004ad84dc8bdf17b", "Open grid (M = 16)",     "#8C6D46", "P", "k = 2–4"),
    ("Empirical",   "net_1747c6ef7ad994157f92", "River (M = 52)",         "#1A1A1A", "h", "k = 1–3"),
    ("RGG",         "rgg_36",                   "Spatial RGG (M = 36)",   "#0E7C7B", "H", "k = 1–10"),
    ("Star",        "star_5",                   "Star (M = 5)",           "#6C3483", "o", "k = 1, 4"),
]

# ==================== 2. LOAD ARCHIVED INDIVIDUAL-GRAPH DATA & KAPPA_MAX ====================
con = sqlite3.connect(str(ROOT / "data/catalog.sqlite"))
zf = zipfile.ZipFile(str(ROOT / "data/archives/selected_inputs.zip"))

mem_dv1 = con.execute(
    "SELECT o.member FROM files f JOIN objects o ON f.sha256=o.sha256 "
    "WHERE f.source_path LIKE '%nonlinear_exit_Dv1_20261008/analysis/HISTORY_ENDPOINTS.csv'"
).fetchone()[0]
rows_dv1 = list(csv.DictReader(io.StringIO(zf.read(mem_dv1).decode("utf-8"))))

mem_f34 = con.execute(
    "SELECT o.member FROM files f JOIN objects o ON f.sha256=o.sha256 "
    "WHERE f.source_path LIKE '%fig34_forest_accessibility_20261010/analysis/fresh/HISTORY_ENDPOINTS.csv'"
).fetchone()[0]
rows_f34 = list(csv.DictReader(io.StringIO(zf.read(mem_f34).decode("utf-8"))))

target_nids = {m[1] for m in NET_META if m[0] not in ("RGG", "Star")}
cap_curves = {}
for sp, mem in con.execute(
    "SELECT f.source_path, o.member FROM files f JOIN objects o ON f.sha256=o.sha256 "
    "WHERE f.source_path LIKE '%/capacity/graphs/net_%.npz'"
):
    nid = sp.split("/")[-1].replace(".npz", "")
    if nid in target_nids:
        z = np.load(io.BytesIO(zf.read(mem)), allow_pickle=True)
        cap_curves[nid] = (z["DN"].astype(float), z["kappa_max"].astype(float), z["degree"].astype(int))

assert target_nids <= set(cap_curves.keys()), f"Missing nids: {target_nids - set(cap_curves.keys())}"

post_pts = defaultdict(list)
pre_loc_pts = defaultdict(list)

for r in rows_dv1:
    nid = r["network_id"]
    if nid not in target_nids:
        continue
    if r["has_pattern"] != "True" or r["endpoint_resolved"] != "True":
        continue
    dn = float(r["Du"])
    th = float(r["last_living_theta"])
    eff_f = float(r["effective_production_cores"]) / float(r["N"])
    if th > 1.0:
        post_pts[nid].append((dn, th))
    elif eff_f < 0.6:
        pre_loc_pts[nid].append((dn, th))

for r in rows_f34:
    nid = r["network_id"]
    if nid not in target_nids:
        continue
    if r["finite_pattern_endpoint"] != "True":
        continue
    dn = float(r["DN"])
    th = float(r["theta_lower"])
    if th > 1.0:
        post_pts[nid].append((dn, th))
    else:
        raise ValueError(f"Unexpected prefold in f34: {r}")

# --- Load 36-patch Spatial RGG ---
st = np.load(str(ROOT / "data/derived/rgg_paths/RGG_PATH_STATES.npz"), allow_pickle=True)
A_rgg = st["adjacency"].astype(float)
L_rgg = np.diag(A_rgg.sum(axis=1)) - A_rgg
G_rgg = np.linalg.inv(np.eye(36) + L_rgg)
s_rgg = np.diag(G_rgg) ** (-0.5)

def exact_kappa_max(Lmat, s_vec, dn_val):
    best = -1.0
    for c_idx in range(len(s_vec)):
        mat = -dn_val * Lmat.copy()
        mat[c_idx, c_idx] += s_vec[c_idx]
        eig_max = float(np.linalg.eigvalsh(mat)[-1])
        if eig_max > best:
            best = eig_max
    return best

rgg_dns_curve = np.linspace(0.0, 0.42, 120)
rgg_kap_curve = np.array([exact_kappa_max(L_rgg, s_rgg, d) for d in rgg_dns_curve])

with open(str(ROOT / "data/derived/rgg_paths/RGG_PATH_METRICS.csv")) as f:
    for r in csv.DictReader(f):
        if r["patterned"] not in ("True", "1", "true"):
            continue
        dn = float(r["DN"])
        th = float(r["theta_end"])
        if th > 1.0:
            post_pts["rgg_36"].append((dn, th))
        else:
            pre_loc_pts["rgg_36"].append((dn, th))

# --- Load 5-patch Star (HISTORY_INPUTS.json) ---
A_star = np.zeros((5, 5), dtype=float)
A_star[0, 1:] = 1.0
A_star[1:, 0] = 1.0
L_star = np.diag(A_star.sum(axis=1)) - A_star
G_star = np.linalg.inv(np.eye(5) + L_star)
s_star = np.diag(G_star) ** (-0.5)

star_dns_curve = np.linspace(0.0, 0.42, 140)
star_kap_curve = np.array([exact_kappa_max(L_star, s_star, d) for d in star_dns_curve])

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
        q = R_vec * (N_vec ** 2)
        eff_f = ((float(np.sum(q)) ** 2) / float(np.sum(q ** 2))) / 5.0
        if th_end > 1.0:
            post_pts["star_5"].append((dn, th_end))
        elif eff_f < 0.6:
            pre_loc_pts["star_5"].append((dn, th_end))

# ==================== 3. PLOT 3x3 SINGLE-NETWORK PANELS ====================
fig = plt.figure(figsize=(7.6, 6.2), dpi=300)
gs = GridSpec(
    3, 3, figure=fig,
    left=0.082, right=0.985, top=0.885, bottom=0.075,
    wspace=0.25, hspace=0.38,
)

panel_letters = list("abcdefghi")

for idx, (fam, nid, title, col, mk, k_label) in enumerate(NET_META):
    row_i, col_i = divmod(idx, 3)
    ax = fig.add_subplot(gs[row_i, col_i])

    # Homogeneous fold reference theta_H = 1
    ax.axhline(1.0, color=GRAY, lw=0.72, ls="-.", zorder=1)
    ax.text(0.005, 1.045, r"$\theta_H$", fontsize=6.0, color=GRAY, va="bottom", ha="left")

    pts = post_pts[nid]
    px = np.array([p[0] for p in pts])
    py = np.array([p[1] for p in pts])

    by_dn = defaultdict(list)
    for d, y in pts:
        by_dn[d].append(y)
    dns_obs = np.array(sorted(by_dn.keys()))
    ymax_obs = np.array([max(by_dn[d]) for d in dns_obs])

    if fam == "RGG":
        kap_at_obs = np.array([exact_kappa_max(L_rgg, s_rgg, d) for d in dns_obs])
        diffs_env = ymax_obs - kap_at_obs
        mae_env = float(np.mean(np.abs(diffs_env)))
        ax.plot(rgg_dns_curve, rgg_kap_curve, color=INK, lw=1.05, ls="--", zorder=5)
        n_total = len(pts) + len(pre_loc_pts[nid])
        badge = f"{k_label}, $n = {n_total}$\nenv MAE = {mae_env:.3f}"
        print(f"{title:24s} ({nid}): n_post={len(pts):3d}, n_pre={len(pre_loc_pts[nid])}, n_DN={len(dns_obs):2d}, env_MAE={mae_env:.5f}, max(ymax-kap)={diffs_env.max():+.4f}")
    elif fam == "Star":
        kap_at_obs = np.array([exact_kappa_max(L_star, s_star, d) for d in dns_obs])
        diffs_env = ymax_obs - kap_at_obs
        mae_env = float(np.mean(np.abs(diffs_env)))
        ax.plot(star_dns_curve, star_kap_curve, color=INK, lw=1.05, ls="--", zorder=5)
        n_total = len(pts) + len(pre_loc_pts[nid])
        badge = f"{k_label}, $n = {n_total}$\nenv MAE = {mae_env:.3f}"
        print(f"{title:24s} ({nid}): n_post={len(pts):3d}, n_pre={len(pre_loc_pts[nid])}, n_DN={len(dns_obs):2d}, env_MAE={mae_env:.5f}, max(ymax-kap)={diffs_env.max():+.4f}")
    else:
        dns_g, kap_g, _ = cap_curves[nid]
        mask_g = (dns_g >= 0.0) & (dns_g <= 0.42)
        kap_at_obs = np.interp(dns_obs, dns_g, kap_g)
        diffs_env = ymax_obs - kap_at_obs
        mae_env = float(np.mean(np.abs(diffs_env)))
        ax.plot(dns_g[mask_g], kap_g[mask_g], color=INK, lw=1.05, ls="--", zorder=5)
        n_total = len(pts) + len(pre_loc_pts[nid])
        badge = f"{k_label}, $n = {n_total}$\nenv MAE = {mae_env:.3f}"
        print(f"{title:24s} ({nid}): n_post={len(pts):3d}, n_pre={len(pre_loc_pts[nid])}, n_DN={len(dns_obs):2d}, env_MAE={mae_env:.5f}, max(ymax-kap)={diffs_env.max():+.4f}")

    # 1) All actual individual trajectory endpoints
    ax.scatter(px, py, s=16, facecolor=col, edgecolor="none", alpha=0.28, zorder=3)
    ax.scatter(px, py, s=16, facecolor="none", edgecolor=col, linewidth=0.45, alpha=0.72, zorder=3.5)

    # 2) Observed per-DN maximum trajectory envelope
    ax.plot(dns_obs, ymax_obs, color=col, lw=1.05, alpha=0.92, zorder=4)

    # 3) Localized prefold collapses as crimson stars
    if pre_loc_pts[nid]:
        pre_x = [p[0] for p in pre_loc_pts[nid]]
        pre_y = [p[1] for p in pre_loc_pts[nid]]
        ax.scatter(
            pre_x, pre_y, marker="*", s=42, color="#BF4054",
            edgecolor=INK, lw=0.35, zorder=6,
        )

    ax.set_xlim(-0.015, 0.425)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4"])

    ax.set_ylim(0.84, 2.98)
    ax.set_yticks([1.0, 1.5, 2.0, 2.5])

    ax.set_title(title, fontsize=7.6, pad=4.5, color=col if fam != "Empirical" else INK, fontweight="bold")
    ax.text(-0.17, 1.055, panel_letters[idx], transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", color=INK, va="bottom", ha="left")

    # Compact stat badge in clean upper-right corner
    ax.text(
        0.955, 0.94, badge, transform=ax.transAxes, va="top", ha="right",
        fontsize=5.6, color="#3A434A", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D8E0E5", lw=0.45, alpha=0.92),
    )

    if row_i == 2:
        ax.set_xlabel(r"Population dispersal $D_N$", fontsize=7.4, labelpad=2.5)
    if col_i == 0:
        ax.set_ylabel(r"Persistence limit $\theta_{\mathrm{end}}$", fontsize=7.4, labelpad=2.5)

# Unified top legend
h_pts = plt.Line2D([0], [0], color=INK, lw=0, marker="o", ms=3.8, mfc="#B8C2C8", mec=INK, mew=0.6)
h_max = plt.Line2D([0], [0], color=INK, lw=1.1, ls="-")
h_kap = plt.Line2D([0], [0], color=INK, lw=1.05, ls="--")
h_th = plt.Line2D([0], [0], color=GRAY, lw=0.75, ls="-.")
h_pre = plt.Line2D([0], [0], color="none", marker="*", ms=7.2, mfc="#BF4054", mec=INK, mew=0.35)

fig.legend(
    [h_pts, h_max, h_kap, h_th, h_pre],
    [
        r"Individual trajectories ($\theta_{\mathrm{end}}$)",
        r"Observed max envelope ($\max\,\theta_{\mathrm{end}}$)",
        r"Max survival capacity ($\hat\kappa_{\max}$)",
        r"Homogeneous fold ($\theta_H = 1$)",
        r"Localized prefold collapse ($\theta_{\mathrm{end}} \leq \theta_H$)",
    ],
    loc="upper center", bbox_to_anchor=(0.53, 0.99),
    ncol=3, frameon=False, fontsize=6.6, handlelength=1.8, columnspacing=1.25, labelspacing=0.35,
)

parser = argparse.ArgumentParser(description="Render Supplementary " + "Figure_S8")
parser.add_argument("--output-dir", type=Path, default=ROOT / "output/supplementary")
args = parser.parse_args()
fig_base = args.output_dir.resolve()
fig_sub = fig_base / "Figure_S8"
fig_sub.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png", "svg"):
    fig.savefig(fig_base / f"Figure_S8.{ext}", dpi=300)
    fig.savefig(fig_sub / f"Figure_S8.{ext}", dpi=300)
export_axes(fig, fig_base, "Figure_S8")
print(f"SAVED: {fig_base}/Figure_S8 + panels")
