"""Conditional spatial prediction from the graph's single-core capacity.

Uses the selected terminal core identity, not terminal population amplitudes,
the observed endpoint mortality, or fitted parameters. Every history remains
in the output; the single-core comparison is explicitly flagged.
"""
from pathlib import Path
import csv
import json
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parents[2]/'data/derived/rgg_paths'


def centered_unit(x):
    y = np.asarray(x, float) - np.mean(x)
    return y / np.linalg.norm(y)


def statistics(rows):
    if not rows:
        return {"n": 0}
    obs = np.array([r["observed_similarity"] for r in rows])
    pred = np.array([r["predicted_similarity"] for r in rows])
    shape = np.array([r["predicted_terminal_shape_correlation"] for r in rows])
    err = pred - obs
    return dict(n=len(rows), pearson=float(np.corrcoef(obs, pred)[0, 1]),
                mae=float(np.abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))),
                max_absolute_error=float(np.abs(err).max()),
                mean_terminal_shape_correlation=float(shape.mean()),
                min_terminal_shape_correlation=float(shape.min()),
                max_modal_overlap_residual=max(r["modal_overlap_residual"] for r in rows),
                max_eigenvalue_residual=max(r["eigenvalue_residual"] for r in rows),
                max_capacity_identity_residual=max(r["capacity_identity_residual"] for r in rows))


def main():
    metrics = list(csv.DictReader((HERE / "RGG_PATH_METRICS.csv").open()))
    with np.load(HERE / "RGG_PATH_STATES.npz") as z:
        A = z["adjacency"].astype(float)
        ids = list(z["ids"])
        onset = z["onset"].copy()
        terminal = z["terminal"].copy()
    n = len(A)
    L = np.diag(A.sum(1)) - A
    laplacian_values, laplacian_vectors = np.linalg.eigh(L)
    G = np.linalg.inv(np.eye(n) + L)
    s = 1 / np.sqrt(np.diag(G))
    lookup = {ident: i for i, ident in enumerate(ids)}
    cache = {}
    output, predicted = [], []
    for r in metrics:
        if r["patterned"] != "True":
            continue
        j = lookup[r["id"]]
        dn = float(r["DN"])
        core = int(r["terminal_peak_node"]) - 1
        if (dn, core) not in cache:
            B = -dn * L.copy()
            B[core, core] += s[core]
            vals, vecs = np.linalg.eigh(B)
            cap = vals[-1]
            profile = vecs[:, -1]
            if profile[core] < 0:
                profile *= -1
            h = np.linalg.solve(cap * np.eye(n) + dn * L, np.eye(n)[:, core])
            eig_res = float(np.linalg.norm(B @ profile - cap * profile))
            identity_res = float(abs(s[core] * h[core] - 1))
            assert np.linalg.norm(profile / profile[core] - h / h[core]) < 1e-10
            cache[(dn, core)] = cap, h, eig_res, identity_res
        cap, h, eig_res, identity_res = cache[(dn, core)]
        on = centered_unit(onset[j, :n])
        end = centered_unit(terminal[j, :n])
        theory = centered_unit(h)
        entry_modes = laplacian_vectors[:, 1:].T @ on
        footprint_modes = laplacian_vectors[core, 1:] / (cap+dn*laplacian_values[1:])
        modal_overlap = float(entry_modes @ footprint_modes / np.linalg.norm(entry_modes)
                              / np.linalg.norm(footprint_modes))
        modal_residual = abs(modal_overlap-float(on @ theory))
        assert modal_residual < 1e-12
        obs = float(on @ end)
        assert abs(obs - float(r["similarity"])) < 1e-12
        core_count = int(r["last_source_count"])
        selected = core_count == 1
        if selected:
            assert r["last_sources"] == str(core + 1)
        theta_end = float(r["theta_end"])
        row = dict(id=r["id"], DN=dn, epsilon=float(r["epsilon"]),
                   history=int(r["history"]), core=core + 1,
                   terminal_source_count=core_count, single_core=selected,
                   predicted_capacity=float(cap),
                   relative_length=float(r["relative_length"]),
                   observed_similarity=obs, predicted_similarity=float(on @ theory),
                   modal_overlap_residual=modal_residual,
                   predicted_terminal_shape_correlation=float(end @ theory),
                   eigenvalue_residual=eig_res, capacity_identity_residual=identity_res)
        output.append(row)
        predicted.append(h / h.max())
    selected = [r for r in output if r["single_core"]]
    summary = dict(
        definition="Graph-only terminal profile conditional on observed selected core: (kappa_hat I + DN L)^(-1) e_c; compare its centered unit vector with the observed entrance pattern.",
        selection="One terminal net-exporting population node: exactly one (L N_end)_i > 1e-8. At DN=0 this selects the geometric high-side node.",
        conditional_inputs=["graph", "DN", "model parameters", "entry population vector", "selected terminal core identity"],
        not_used=["observed endpoint mortality", "terminal population amplitudes", "terminal production profile", "fitted parameters"],
        all_patterned=len(output), single_core=statistics(selected),
        excluded_multicore=dict(Counter(str(r["DN"]) for r in output if not r["single_core"])),
        by_DN={str(d): statistics([r for r in selected if r["DN"]==d]) for d in sorted({r["DN"] for r in output})})
    with (HERE / "RGG_OVERLAP_PREDICTION.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    np.savez_compressed(HERE / "RGG_PREDICTED_TERMINAL_SHAPES.npz",
                        ids=np.array([r["id"] for r in output]),
                        population=np.array(predicted))
    (HERE / "RGG_OVERLAP_PREDICTION.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
