# Accessible and Inaccessible Routes to Tipping Evasion on Dispersal Networks

Code, numerical solvers, analytical verification scripts, and source datasets accompanying the manuscript:

> **Accessible and inaccessible routes to tipping evasion on dispersal networks**
> Zifeng Hu, Wei Gou, Junfeng Li, Wei Lin, Yang-Yu Liu & Jiliang Hu

## Repository Structure

```text
.
├── code/
│   ├── model.py                   # Quadratic RN^2 graph equations, Schur resource elimination & full Jacobian
│   ├── data_access.py             # SQLite + ZIP archive reader for preserved network histories
│   ├── verify_package.py          # Zero-dependency SHA-256 verification of files & archived inputs
│   ├── run_theory_checks.py       # Unified runner for analytical derivations & C++17 ablations
│   ├── reproduce_all.py           # Master script to regenerate main (Figs. 1-6) and SI (Figs. S1-S10) figures
│   ├── reproduce_figures.py       # Regenerate main figures 1-6 from archived/derived inputs
│   ├── simulation/
│   │   ├── quickstart_demo.py         # Minimal runnable Eq. (6) + BDF 5-patch star demo across D_A
│   │   ├── quasistatic_ode_engine.py  # Sparse BDF quasistatic continuation engine (BA size-scaling ensemble)
│   │   ├── size_scaling_campaign.py   # BA & open-lattice network growth campaign driver (Fig. 2e,f)
│   │   └── frozen_exit_engine.py      # Reference BDF forward integration & stationarity/stability classifier
│   ├── continuation/
│   │   ├── ring_c16_atlas.py          # Full-system branch atlas continuation on C_16 cycle (Fig. 4a)
│   │   ├── star/                      # 5-patch star organizer, exact 3+1 reduction & k=3..8 scan (Fig. 4b-f)
│   │   ├── rgg_morse/                 # 36-patch geometric network branch & local Morse organizer (Fig. 5d,e)
│   │   ├── star4/                     # Full 4-patch star leaf-dominated postfold continuation (Fig. S5c)
│   │   └── path10/                    # 10-patch path fold/branch continuation & trajectories (Fig. S5a)
│   ├── cross_models/
│   │   ├── verify_saturating_cooperation.py  # Saturating cooperative ecology verification (Table S1, Fig. S1a)
│   │   ├── verify_fhn.py                     # FitzHugh-Nagumo activator-inhibitor verification (Table S1, Fig. S1b)
│   │   └── verify_two_field_sis.py           # Two-field saturated-treatment SIS verification (Table S1, Fig. S1c)
│   ├── interventions/
│   │   ├── rgg_competitor_removal/    # Paired targeted competitor-removal experiments (Fig. S4c,d)
│   │   └── capacity_fold_audit/       # Ensemble single-source capacity & 376-fold audits (Fig. 2-3, Fig. S2)
│   ├── analysis/
│   │   ├── reconnection_universality_ablations.cpp  # C++17 Morse organizer, universality & ablations (Fig. S3)
│   │   ├── star5_noise_ramp_robustness.cpp          # C++17 finite-rate ramping & stochastic noise robustness on S_5
│   │   ├── compute_star_orientation_reversal.py     # Star Morse curvature decomposition & k=3..100 scaling (Fig. S4)
│   │   ├── compute_fig6_theory.py                   # Spectral onset envelopes & single-source capacity bounds (Fig. 6)
│   │   ├── compute_fig6_edge_bifurcations.py        # Full-system edge-D_N bifurcations & forward dynamics (Fig. S7)
│   │   ├── verify_fig6_path_cycle_exclusion.py      # 500-seed multi-start Newton postfold exclusion audit (P_16, C_16)
│   │   ├── check_*.py                               # Exact analytical map, expansion, Morse & persistence checks
│   │   ├── audit_star_selection.py                  # Five-patch star forward selection Wilson-interval audit (Fig. 4e)
│   │   └── predict_rgg_overlap.py                   # Zero-parameter single-source spatial profile & overlap check (Fig. 5)
│   ├── derive/                        # Kept symlink-free copy of ring_c16_atlas.py for legacy reproduce_figures
│   └── plots/                         # Figure 1-6 & SI (Figs. S1-S10) panel/composition scripts
├── data/
│   ├── FIGURE_INPUTS.json             # Manifest mapping main figures 1-4 to archived trajectories
│   ├── catalog.sqlite                 # Content-addressed index for selected_inputs.zip
│   ├── archives/selected_inputs.zip   # Preserved network realizations and trajectories (~24 MB)
│   ├── rgg_history_ledger.csv         # Complete 550-history random geometric graph ledger
│   ├── tables/                        # Tabulated threshold summaries
│   ├── derived/                       # Verified continuation, Morse slice, Figure 6 & RGG derived outputs
│   └── supplementary/                 # Consolidated tables/JSONs for Supplementary Figures S1-S3, S5-S6
├── environment/
│   └── tested-versions.json           # Exact Python library versions verified during development
├── LICENSE                            # MIT License
├── MANIFEST.json                      # SHA-256 checksums for all tracked files
└── requirements.txt                   # Python package dependencies
```

## Setup

- **Python**: Python 3.12+ (pure-Python `verify_package.py`, `render_si_figures.py`, and `render_fig5_de_panels.py` run using only the Python standard library; ODE integration, continuation, and full plotting require `requirements.txt`, plus `mpmath` for arbitrary-precision checks in `code/continuation/star/study.py`).
- **C++**: Any C++17 compiler (`g++` or `clang++`) with LAPACK/BLAS (`-framework Accelerate` on macOS; `-llapack -lblas` on Linux) for `code/analysis/reconnection_universality_ablations.cpp`.

```bash
python3 -m pip install -r requirements.txt
```

## Quick Start

1. **Verify repository integrity (no third-party packages required):**
   ```bash
   python3 code/verify_package.py
   ```
2. **Run a quick minimal 5-patch star demonstration (requires NumPy/SciPy):**
   ```bash
   python3 code/simulation/quickstart_demo.py
   ```
3. **Reproduce pure-stdlib Supplementary Figures (S1, S2, S3, S5, S6) and Figure 5d,e (Python stdlib only), or all ten SI figures S1–S10 (with NumPy/SciPy/Matplotlib):**
   ```bash
   python3 code/reproduce_all.py --si-only --output output
   python3 code/reproduce_all.py --all-si --output output
   python3 code/reproduce_all.py --fig5-de-only --output output
   ```
4. **Compile and run the C++17 cross-model Morse universality & ablation solver:**
   ```bash
   python3 code/run_theory_checks.py --cpp-only
   ```
5. **Reproduce all analytical verification scripts and full figure suite (requires NumPy/SciPy/Matplotlib):**
   ```bash
   python3 code/run_theory_checks.py --with-cpp
   python3 code/reproduce_all.py --output output
   ```

## Mapping Between Manuscript Figures and Code

| Manuscript Item | Core Computation & Analysis Scripts | Plotting / Composition Scripts | Primary Data Inputs |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | `code/model.py`, `code/simulation/frozen_exit_engine.py`, `code/simulation/quickstart_demo.py` | `code/plots/update_fig1_panel_b.py` | `data/derived/figure1_layout/`, `data/archives/selected_inputs.zip` |
| **Fig. 2** | `code/simulation/quasistatic_ode_engine.py`, `size_scaling_campaign.py`, `capacity_fold_audit/` | `code/plots/render_fig2_*.py`, `compose_fig2.py` | `data/derived/manuscript_theory/`, `data/archives/selected_inputs.zip` |
| **Fig. 3** | `code/interventions/capacity_fold_audit/{prepare_capacity.py, rank_reversal_analyze.py}`, `check_general_transport_map.py` | `code/plots/render_fig3_*.py`, `compose_fig3.py` | `data/derived/manuscript_theory/` |
| **Fig. 4** | `code/continuation/ring_c16_atlas.py`, `code/continuation/star/*.py`, `audit_star_selection.py` | `code/plots/render_fig4.py`, `compose_fig4.py` | `data/derived/ring_c16_atlas_DN0.07.json`, `data/derived/figure4_layout/` |
| **Fig. 5** | `code/continuation/rgg_morse/*.py`, `code/analysis/predict_rgg_overlap.py` | `code/plots/render_fig5.py`, `render_fig5_de_panels.py` | `data/derived/rgg_morse/`, `data/derived/rgg_paths/`, `data/derived/rgg_synthesis/` |
| **Fig. 6** | `code/analysis/compute_fig6_theory.py`, `code/analysis/check_exact_persistence_bound.py` | `code/plots/render_fig6.py` | `data/derived/figure6_theory/` |
| **Table S1, Fig. S1** | `code/cross_models/verify_{saturating_cooperation, fhn, two_field_sis}.py` | `code/plots/render_si_figures.py` | `data/supplementary/cross_model/` |
| **Fig. S2** | `code/interventions/capacity_fold_audit/{prepare_folds.py, audit_folds.py}`, `check_full_fold_expansion.py` | `code/plots/render_si_figures.py` | `data/supplementary/capacity_audit/`, `data/derived/manuscript_theory/` |
| **Fig. S3** | `code/analysis/reconnection_universality_ablations.cpp` | `code/plots/render_si_figures.py` | `data/derived/manuscript_theory/MORSE_UNIVERSALITY_ABLATIONS.json` |
| **Fig. S4** | `code/analysis/compute_star_orientation_reversal.py` | `code/plots/render_si_star_orientation_scaling.py` | `data/derived/manuscript_theory/STAR_ORIENTATION_REVERSAL.json` |
| **Fig. S5** | `code/interventions/rgg_competitor_removal/{prepare.py, run.py, analyze.py}` | `code/plots/render_si_figures.py` | `data/supplementary/rgg_intervention/` |
| **Fig. S6** | `code/continuation/star4/calculate_star4_branch.py`, `code/continuation/path10/*.py`, `check_exact_persistence_bound.py` | `code/plots/render_si_figures.py` | `data/supplementary/persistence_regimes/` |
| **Fig. S7** | `code/analysis/compute_fig6_edge_bifurcations.py`, `code/analysis/verify_fig6_path_cycle_exclusion.py` | `code/plots/render_si_fig6_bifurcations.py` | `data/derived/figure6_theory/FIG6_EDGE_BIFURCATIONS.json`, `data/derived/manuscript_theory/FIG6_PATH_CYCLE_EXCLUSION_AUDIT.json` |
| **Fig. S8** | `code/interventions/capacity_fold_audit/prepare_capacity.py`, `code/simulation/quasistatic_ode_engine.py` | `code/plots/render_si_s8_theta_end.py` | `data/catalog.sqlite`, `data/archives/selected_inputs.zip`, `data/derived/rgg_paths/` |
| **Fig. S9** | `code/simulation/quasistatic_ode_engine.py` | `code/plots/render_si_s9_surviving_fraction.py` | `data/catalog.sqlite`, `data/archives/selected_inputs.zip`, `data/derived/rgg_paths/` |
| **Fig. S10** | `code/simulation/size_scaling_campaign.py`, Newton 24×24 equilibrium solver in `render_si_s10_terminal_mechanisms.py` | `code/plots/render_si_s10_terminal_mechanisms.py` | `data/catalog.sqlite`, `data/archives/selected_inputs.zip`, `data/derived/rgg_paths/` |
| **S5 noise/ramp** | `code/analysis/star5_noise_ramp_robustness.cpp` | — | `data/derived/manuscript_theory/STAR5_NOISE_RAMP_ROBUSTNESS.json` |

## Third-Party Data Provenance

The empirical dendritic river network (52-reach Bear Valley Creek component of `MiddleFork04.ssn`, network 1) was extracted from the US Environmental Protection Agency `SSN2` repository (`https://github.com/USEPA/SSN2`, commit `d454f61dc877cafc570434ee819ebe4285406766`) and represented as an undirected unit-conductance graph.

## License

Released under the [MIT License](LICENSE).
