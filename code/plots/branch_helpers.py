"""Figure 4 data panels (accessibility; see REDRAW_PLAN.md, Fig. 4).
b  exact branch collision on the four-leaf star: local equilibrium branches at D_N = 0.130 and 0.131 (full 10D stability)
   and the fold gap against D_N - D_A (inset), which opens as a square root
c  route plane at D_N = 0.04: star histories fork at onset into hub and leaf routes; K5 histories always return to the
   shared quotient
d  share of forward histories that reach the most persistent refuge, star versus K5
Data: analysis/star_accessibility/derivations/bifurcation/{BRANCH_SCAN.csv, FOLD_PAIR.json, ORGANIZER.json};
Computation/legacy/star_leaf_candidate_20261007/pressure_validation (matched histories);
Computation/campaigns/star_complete_routes_20261029/results (star and K5 histories, exploratory protocol).
Outputs: Figure_4/square_panels/Figure_4_{b,c,d}."""
from package_paths import WORK, FIGURE_WORK
import csv, json, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clean_style as S
import render_fig2_panels as F2
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

HERE = str(FIGURE_WORK); OUT = os.path.join(HERE, 'Figure_4', 'square_panels')
ROOT = str(WORK)
BF = os.path.join(HERE, '..', 'analysis', 'star_accessibility', 'derivations', 'bifurcation')
ARCH = f'{ROOT}/Computation/legacy/star_leaf_candidate_20261007/pressure_validation'
ROUTES = f'{ROOT}/Computation/campaigns/star_complete_routes_20261029/results'
FOLDS = os.path.join(HERE, '..', 'analysis', 'star_three_questions_revision', 'FULL_FOLD_BOUNDARIES.csv')
HUB, LEAF, KC, JUMP_COL = S.HUB, S.LEAF, '#2E7D6B', '#B23A48'
DA, DC, CUT_K5 = 0.130808835095842, 0.1486770409, 1/7

def tracks_at(scan, d):
    """Continue branches across theta by optimal assignment of neighbouring equilibria (as in redraw_figure3_five.py)."""
    rows = scan[np.abs(scan['DN'] - d) < 1e-11]; tracks = []; active = []
    for t in np.unique(rows['theta']):
        cur = rows[rows['theta'] == t]; pairs = []
        if active:
            old = np.array([[tracks[i][-1][k] for k in ['N_h', 'N_H', 'N_L']] for i in active])
            new = np.c_[cur['N_h'], cur['N_H'], cur['N_L']]
            cost = np.linalg.norm(old[:, None, :] - new[None, :, :], axis=2); ii, jj = linear_sum_assignment(cost)
            pairs = [(active[i], j) for i, j in zip(ii, jj) if cost[i, j] < .11]
        used = {j for _, j in pairs}; nxt = []
        for i, j in pairs: tracks[i].append(cur[j]); nxt.append(i)
        for j in range(len(cur)):
            if j not in used: tracks.append([cur[j]]); nxt.append(len(tracks) - 1)
        active = nxt
    return [np.array([[r[k] for k in ['theta', 'N_h', 'N_H', 'N_L', 'full_alpha']] for r in tr]) for tr in tracks if len(tr) > 1]

def draw_branches(ax, scan, d):
    for tr in tracks_at(scan, d):
        tr = tr[tr[:, 0] <= 1.0061]
        if len(tr) < 2: continue
        stable = np.maximum(tr[:-1, 4], tr[1:, 4]) < 1e-7; low = np.maximum(tr[:-1, 1], tr[1:, 1]) < 1.2
        codes = np.where(stable, np.where(low, 2, 1), 0); cuts = np.r_[0, np.flatnonzero(np.diff(codes) != 0) + 1, len(codes)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            p = tr[a:b + 1]; c = codes[a]
            ax.plot(p[:, 0], p[:, 1], color=HUB if c == 1 else LEAF if c == 2 else S.GRAY, lw=1.15 if c else .8, ls='-' if c else S.UNSTABLE, zorder=3)
