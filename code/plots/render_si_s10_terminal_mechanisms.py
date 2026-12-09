import argparse
import csv
import json
import sqlite3
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
from scipy.sparse import diags, eye as speye, csc_matrix, bmat
from scipy.sparse.linalg import spsolve

# ==================== 1. UNIFIED MANUSCRIPT STYLE ====================
INK = "#252B30"
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 7.6,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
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

POP_CMAP = LinearSegmentedColormap.from_list(
    "pop_warm", ["#F7F8F9", "#DCE7EE", "#7FA4C0", "#2A5B84", "#102840"]
)

# ==================== 2. LOAD PANEL a: SIZE SCALING M = 16 .. 1024 ====================
con = sqlite3.connect(str(ROOT / "data/catalog.sqlite"))
cur = con.cursor()
zf = zipfile.ZipFile(str(ROOT / "data/archives/selected_inputs.zip"))

def get_members(pat):
    return cur.execute(
        "SELECT f.source_path, o.member FROM files f JOIN objects o ON f.sha256=o.sha256 WHERE f.source_path LIKE ?",
        (pat,),
    ).fetchall()

sum_mems = get_members("%scale_free_size_scaling_20261028/results/%/summary.json")
cur_mems = dict(get_members("%scale_free_size_scaling_20261028/results/%/curve.json"))

size_data = defaultdict(list)
for sp, mem in sum_mems:
    sd = json.loads(zf.read(mem).decode("utf-8"))
    if not sd.get("observed_postfold_pattern"):
        continue
    cp = sp.replace("/summary.json", "/curve.json")
    curve = json.loads(zf.read(cur_mems[cp]).decode("utf-8"))
    liv = [pt for pt in curve if pt.get("status") != "extinct" and pt.get("n_max", 0) > 1e-3]
    if not liv:
        continue
    last = liv[-1]
    size_data[(sd["tag"], float(sd["DN"]), int(sd["M"]))].append((
        float(last["high_count"]),
        float(last["theta"]),
        float(sd["kappa_max"]),
        float(sd["terminal_production_share"]),
    ))

# ==================== 3. COMPUTE PANEL b: 24x24 OPEN GRID EQUILIBRIUM ====================
def simulate_open_lattice(Lside=24, DN=0.01, seed=7):
    M = Lside * Lside
    rows_l, cols_l, vals_l = [], [], []
    deg = np.zeros(M)
    for r in range(Lside):
        for c in range(Lside):
            u = r * Lside + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < Lside and 0 <= nc < Lside:
                    v = nr * Lside + nc
                    rows_l.append(u); cols_l.append(v); vals_l.append(-1.0)
                    deg[u] += 1.0
            rows_l.append(u); cols_l.append(u); vals_l.append(deg[u])
    Lmat = csc_matrix((vals_l, (rows_l, cols_l)), shape=(M, M))

    rng = np.random.default_rng(seed)
    th0 = 0.80
    N_hom = (1.0 + np.sqrt(1.0 - th0**2)) / th0
    R_hom = 2.0 / (1.0 + N_hom**2)
    N = N_hom * (1.0 + 1e-3 * rng.standard_normal(M))
    R = R_hom * np.ones(M)

    def newton_polish(N_in, R_in, theta, max_it=20):
        N_cur, R_cur = N_in.copy(), R_in.copy()
        for _ in range(max_it):
            fN = R_cur * N_cur**2 - theta * N_cur - DN * (Lmat @ N_cur)
            fR = 2.0 - R_cur - R_cur * N_cur**2 - (Lmat @ R_cur)
            res = max(np.max(np.abs(fN)), np.max(np.abs(fR)))
            if res < 1e-13:
                return N_cur, R_cur, res
            J_NN = diags(2.0 * R_cur * N_cur - theta, format="csc") - DN * Lmat
            J_NR = diags(N_cur**2, format="csc")
            J_RN = diags(-2.0 * R_cur * N_cur, format="csc")
            J_RR = diags(-1.0 - N_cur**2, format="csc") - Lmat
            J = bmat([[J_NN, J_NR], [J_RN, J_RR]], format="csc")
            step = spsolve(J, -np.concatenate([fN, fR]))
            if np.max(np.abs(step)) > 1.0:
                return N_in, R_in, 1.0
            N_cur = np.maximum(N_cur + step[:M], 0.0)
            R_cur = np.maximum(R_cur + step[M:], 0.0)
        fN = R_cur * N_cur**2 - theta * N_cur - DN * (Lmat @ N_cur)
        fR = 2.0 - R_cur - R_cur * N_cur**2 - (Lmat @ R_cur)
        return N_cur, R_cur, max(np.max(np.abs(fN)), np.max(np.abs(fR)))

    def relax(N_in, R_in, theta, dt=0.4, nsteps=85):
        N_cur, R_cur = N_in.copy(), R_in.copy()
        A_N = speye(M, format="csc") + dt * (theta * speye(M, format="csc") + DN * Lmat)
        A_R_base = speye(M, format="csc") + dt * (speye(M, format="csc") + Lmat)
        for _ in range(nsteps):
            A_R = A_R_base + dt * diags(N_cur * N_cur, format="csc")
            R_cur = spsolve(A_R, R_cur + dt * 2.0)
            N_cur = np.maximum(spsolve(A_N, N_cur + dt * R_cur * N_cur * N_cur), 0.0)
        return N_cur, R_cur

    thetas = list(np.linspace(0.80, 1.85, 22)) + list(np.linspace(1.87, 1.936, 14))
    last_living = None
    for th in thetas:
        N_next, R_next = relax(N, R, th)
        if np.max(N_next) > 0.5:
            N, R = N_next, R_next
            last_living = (th, N.copy(), R.copy())
        else:
            break
    th_f, Nf, Rf = last_living
    Nf, Rf = relax(Nf, Rf, th_f, dt=0.25, nsteps=500)
    Nf, Rf, res_f = newton_polish(Nf, Rf, th_f, max_it=20)
    grid_N = Nf.reshape(Lside, Lside)
    grid_R = Rf.reshape(Lside, Lside)
    peaks = []
    for r in range(Lside):
        for c in range(Lside):
            val = grid_N[r, c]
            if val > 0.8:
                nbrs = [
                    grid_N[r + dr, c + dc]
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= r + dr < Lside and 0 <= c + dc < Lside
                ]
                if val >= max(nbrs):
                    peaks.append((r, c, val))
    print(f"{Lside}x{Lside} open grid (DN={DN}): theta={th_f:.4f}, residual={res_f:.2e}, n_peaks={len(peaks)}")
    assert res_f < 1e-13, f"Residual too large: {res_f}"
    return th_f, grid_N, grid_R, peaks

th_lat, grid_N, grid_R, lat_peaks = simulate_open_lattice(Lside=24, DN=0.01, seed=7)

# ==================== 4. LOAD PANEL c: 36-PATCH RGG AT DN = 0.30 ====================
st = np.load(str(ROOT / "data/derived/rgg_paths/RGG_PATH_STATES.npz"), allow_pickle=True)
ids = list(st["ids"])
adj = st["adjacency"]
xy = st["coordinates"]
L_rgg = np.diag(adj.sum(axis=1)) - adj
with open(str(ROOT / "data/derived/rgg_paths/RGG_PATH_METRICS.csv")) as f:
    rgg_rows = {r["id"]: r for r in csv.DictReader(f)}

idx_single = next(
    i for i, hid in enumerate(ids)
    if float(rgg_rows[hid]["DN"]) == 0.3
    and int(float(rgg_rows[hid]["last_source_count"])) == 1
    and rgg_rows[hid]["last_sources"] == "23"
)
idx_clique = next(
    i for i, hid in enumerate(ids)
    if float(rgg_rows[hid]["DN"]) == 0.3
    and int(float(rgg_rows[hid]["last_source_count"])) == 4
)

N_rgg_s = st["terminal"][idx_single, :36]
N_rgg_c = st["terminal"][idx_clique, :36]
th_rgg_s = float(rgg_rows[ids[idx_single]]["theta_end"])
th_rgg_c = float(rgg_rows[ids[idx_clique]]["theta_end"])
clique_nodes = np.where((L_rgg @ N_rgg_c) > 1e-8)[0]
single_node = np.where((L_rgg @ N_rgg_s) > 1e-8)[0]

# ==================== 5. BUILD CLEAN 1x3 FIGURE ====================
fig = plt.figure(figsize=(8.2, 3.05), dpi=300)
gs = GridSpec(
    1, 3, figure=fig,
    left=0.058, right=0.985, top=0.805, bottom=0.17,
    wspace=0.29, width_ratios=[1.08, 1.02, 1.24],
)

# --- Panel a: Size scaling M = 16 .. 1024 ---
ax_a = fig.add_subplot(gs[0, 0])
for (tag, dn, col, ls, mk, lbl) in [
    ("olat", 0.00, "#C48A5A", "-", "s", r"Open grid, $D_N=0$"),
    ("olat", 0.01, "#8C5A32", "-", "o", r"Open grid, $D_N=0.01$"),
    ("olat", 0.10, "#523218", "--", "^", r"Open grid, $D_N=0.10$"),
    ("g3",   0.01, "#0072B2", "-", "o", r"BA ($D_N=0, 0.01, 0.10$)"),
]:
    Ms = sorted([m for (t, d, m) in size_data if t == tag and abs(d - dn) < 1e-9])
    means, los, his = [], [], []
    for m in Ms:
        hcs = [x[0] for x in size_data[(tag, dn, m)]]
        means.append(np.mean(hcs)); los.append(np.min(hcs)); his.append(np.max(hcs))
    means, los, his = np.array(means), np.array(los), np.array(his)
    ax_a.errorbar(
        Ms, means, yerr=[means - los, his - means], color=col, ls=ls, marker=mk,
        ms=3.1, mfc="white", mec=col, mew=0.8, lw=1.15,
        capsize=1.8, elinewidth=0.7, label=lbl, zorder=4 if tag == "g3" else 3,
    )

ax_a.axhline(1.0, color="#B8C2C8", lw=0.65, ls=":", zorder=1)
ax_a.set_xscale("log", base=2)
ax_a.set_xticks([16, 32, 64, 128, 256, 512, 1024])
ax_a.set_xticklabels(["16", "32", "64", "128", "256", "512", "1024"], fontsize=6.1)
ax_a.set_ylim(0.4, 8.4)
ax_a.set_xlabel(r"Network size $M$")
ax_a.set_ylabel("Active peaks before collapse")
ax_a.legend(loc="upper left", frameon=False, handlelength=1.7, labelspacing=0.22, fontsize=5.8)
ax_a.text(92, 0.56, "BA: 210/210 single-patch", fontsize=5.9, color="#0072B2", fontweight="bold")
ax_a.set_title("Size scaling of terminal peaks", fontsize=7.4, pad=7.0)

# Clean non-overlapping inset
ax_in = ax_a.inset_axes([0.21, 0.39, 0.44, 0.27])
for dn, col, mk in [(0.00, "#C48A5A", "s"), (0.01, "#8C5A32", "o"), (0.10, "#523218", "^")]:
    Ms = sorted([m for (t, d, m) in size_data if t == "olat" and abs(d - dn) < 1e-9])
    ratios = [np.mean([x[1] / x[2] for x in size_data[("olat", dn, m)]]) for m in Ms]
    ax_in.plot(Ms, ratios, color=col, marker=mk, ms=2.2, lw=0.85, mfc="white", mew=0.55)
ax_in.axhline(1.0, color="#6E7880", lw=0.65, ls="--")
ax_in.set_xscale("log", base=2)
ax_in.set_xticks([16, 128, 1024])
ax_in.set_xticklabels(["16", "128", "1024"], fontsize=5.4)
ax_in.set_ylim(0.92, 1.04)
ax_in.set_yticks([0.95, 1.00])
ax_in.tick_params(axis="y", labelsize=5.4)
ax_in.set_ylabel(r"$\theta_{\mathrm{end}}/\hat\kappa_{\max}$", fontsize=5.9, labelpad=0.8)
ax_in.set_title("Open grid fold ratio", fontsize=5.7, pad=1.8)
ax_in.patch.set_alpha(0.95)

# --- Panel b: 24x24 open grid spatial decoupling ---
ax_b = fig.add_subplot(gs[0, 1])
im = ax_b.imshow(
    grid_N, cmap=POP_CMAP, origin="lower", vmin=0.0, vmax=max(2.15, grid_N.max()),
    interpolation="nearest", aspect="equal",
)
ax_b.contour(grid_R, levels=[1.80], colors=["#168C88"], linewidths=0.95, linestyles="--", origin="lower", zorder=5)

ax_b.set_xticks(np.arange(-0.5, 24, 1), minor=True)
ax_b.set_yticks(np.arange(-0.5, 24, 1), minor=True)
ax_b.grid(which="minor", color="#D8E0E5", lw=0.22, alpha=0.65)
ax_b.tick_params(which="minor", length=0)
ax_b.set_xticks([0, 5, 11, 17, 23])
ax_b.set_yticks([0, 5, 11, 17, 23])
ax_b.set_xticklabels(["1", "6", "12", "18", "24"])
ax_b.set_yticklabels(["1", "6", "12", "18", "24"])
ax_b.set_xlabel("Grid column")
ax_b.set_ylabel("Grid row")

ax_b.plot([], [], color="#168C88", lw=0.95, ls="--", label=r"Resource halo ($R_i=1.8$, $\ell_R=1$)")
ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), frameon=False, fontsize=5.8, handlelength=1.5, borderpad=0.05)
ax_b.set_title(
    f"Decoupled peaks (24×24 grid, $D_N=0.01$)\n"
    f"{len(lat_peaks)} independent peaks at $\\theta={th_lat:.3f}$ ($\\approx\\hat\\kappa_{{\\max}}$)",
    fontsize=6.9, pad=13.5,
)
cbar_b = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.03)
cbar_b.set_label(r"Population $N_i$", fontsize=6.4, labelpad=2.0)
cbar_b.ax.tick_params(labelsize=5.9)

# --- Panel c: 36-patch RGG at DN = 0.30 (Single vs K4 clique) ---
gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 2], wspace=0.08)

def draw_rgg_state(ax, N_vec, active_idx, highlight_edges, title, subtitle, accent_col):
    segs, hi_segs = [], []
    act_set = set(active_idx.tolist())
    for i in range(36):
        for j in range(i + 1, 36):
            if adj[i, j] > 0:
                seg = [xy[i], xy[j]]
                if highlight_edges and (i in act_set and j in act_set):
                    hi_segs.append(seg)
                else:
                    segs.append(seg)
    ax.add_collection(LineCollection(segs, colors="#CFD7DD", linewidths=0.5, zorder=1))
    if hi_segs:
        ax.add_collection(LineCollection(hi_segs, colors=accent_col, linewidths=1.45, zorder=2))

    vmax = 1.65
    sizes = 15 + 44 * (N_vec / vmax)
    sc = ax.scatter(
        xy[:, 0], xy[:, 1], s=sizes, c=N_vec, cmap=POP_CMAP, vmin=0, vmax=vmax,
        edgecolor=INK, linewidth=0.42, zorder=3,
    )
    ax.scatter(
        xy[active_idx, 0], xy[active_idx, 1], s=sizes[active_idx] + 24,
        facecolor="none", edgecolor=accent_col, linewidth=1.15, zorder=4,
    )
    ax.set_aspect("equal")
    pad = 0.08
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#C4CCD2"); sp.set_linewidth(0.6)
    ax.set_title(title + "\n" + subtitle, fontsize=6.4, pad=3.5, color=INK)
    return sc

ax_c1 = fig.add_subplot(gs_c[0, 0])
draw_rgg_state(
    ax_c1, N_rgg_s, single_node, False,
    "Single-patch (33/50)",
    f"Patch 23 ($k=2$), $\\theta_{{\\mathrm{{end}}}}={th_rgg_s:.3f}$",
    "#0072B2",
)
px, py = xy[single_node[0]]
ax_c1.annotate(
    "23", xy=(px, py), xytext=(px - 0.16, py - 0.15),
    fontsize=6.1, color="#0072B2", fontweight="bold",
    arrowprops=dict(arrowstyle="-", color="#0072B2", lw=0.55),
)

ax_c2 = fig.add_subplot(gs_c[0, 1])
sc2 = draw_rgg_state(
    ax_c2, N_rgg_c, clique_nodes, True,
    "Multi-patch $K_4$ (17/50)",
    f"6 internal links, $\\theta_{{\\mathrm{{end}}}}={th_rgg_c:.3f}$",
    "#BF4054",
)
cx_m, cy_m = xy[clique_nodes].mean(axis=0)
ax_c2.annotate(
    "$K_4$ cluster\n{1,13,16,18}", xy=(cx_m, cy_m), xytext=(0.04, 0.08),
    fontsize=5.7, color="#BF4054", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#E6B8BF", lw=0.45, alpha=0.92),
    arrowprops=dict(arrowstyle="->", color="#BF4054", lw=0.7),
)

title_c = fig.text(
    0.808, 0.892, r"Strong-dispersal spatial endpoints ($D_N = 0.30$)",
    ha="center", va="bottom", fontsize=7.2, color=INK,
)

# Shared horizontal colorbar nicely below panel c (aligned inside bottom margin)
cax_c = fig.add_axes([0.70, 0.105, 0.22, 0.025])
cb_c = fig.colorbar(sc2, cax=cax_c, orientation="horizontal")
cb_c.set_label(r"Terminal population $N_i$", fontsize=6.2, labelpad=1.2)
cb_c.set_ticks([0.0, 0.8, 1.6])
cb_c.ax.tick_params(labelsize=5.8, length=2.0)

# Crisp panel letters a, b, c
let_a = fig.text(0.012, 0.905, "a", fontsize=10.0, fontweight="bold", color=INK)
let_b = fig.text(0.352, 0.905, "b", fontsize=10.0, fontweight="bold", color=INK)
let_c = fig.text(0.642, 0.905, "c", fontsize=10.0, fontweight="bold", color=INK)

parser = argparse.ArgumentParser(description="Render Supplementary " + "Figure_S10")
parser.add_argument("--output-dir", type=Path, default=ROOT / "output/supplementary")
args = parser.parse_args()
fig_base = args.output_dir.resolve()
fig_sub = fig_base / "Figure_S10"
panels_dir = fig_sub / "panels"
fig_sub.mkdir(parents=True, exist_ok=True)
panels_dir.mkdir(parents=True, exist_ok=True)

for ext in ("pdf", "png", "svg"):
    fig.savefig(fig_base / f"Figure_S10.{ext}", dpi=300)
    fig.savefig(fig_sub / f"Figure_S10.{ext}", dpi=300)

# Export standalone letter-free panels a, b, c cleanly
for t in (let_a, let_b, let_c):
    t.set_visible(False)

panel_groups = {
    "a": ([ax_a, ax_in], False),
    "b": ([ax_b, cbar_b.ax], False),
    "c": ([ax_c1, ax_c2, cax_c], True),
}
all_axes = [ax_a, ax_in, ax_b, cbar_b.ax, ax_c1, ax_c2, cax_c]

for letter, (keep_axes, show_title_c) in panel_groups.items():
    for ax in all_axes:
        ax.set_visible(ax in keep_axes)
    title_c.set_visible(show_title_c)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(panels_dir / f"Figure_S10_{letter}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)

(panels_dir / "PANELS.json").write_text(json.dumps({
    "figure": "Figure_S10",
    "panels": ["a", "b", "c"],
    "panel_letters_removed": ["a", "b", "c"],
    "source": "native Matplotlib artists; data unchanged",
}, indent=2) + "\n")
print(f"SAVED: {fig_base}/Figure_S10 + panels")
