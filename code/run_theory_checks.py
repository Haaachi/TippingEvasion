"""Run analytical & numerical verification checks across theory and C++ ablations."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PYTHON_CHECKS = [
    "code/analysis/check_general_transport_map.py",
    "code/analysis/check_full_fold_expansion.py",
    "code/analysis/check_morse_coefficients.py",
    "code/analysis/check_exact_persistence_bound.py",
    "code/analysis/audit_star_selection.py",
    "code/analysis/predict_rgg_overlap.py",
]


def run_cpp_ablation():
    cpp = ROOT / "code/analysis/reconnection_universality_ablations.cpp"
    ref = json.loads((ROOT / "data/derived/manuscript_theory/MORSE_UNIVERSALITY_ABLATIONS.json").read_text())
    lapack_flags = ["-framework", "Accelerate"] if sys.platform == "darwin" else ["-llapack", "-lblas"]
    with tempfile.TemporaryDirectory(prefix="tipping-cpp-") as tmp:
        exe = Path(tmp) / "morse_ablation"
        out_json = Path(tmp) / "MORSE_UNIVERSALITY_ABLATIONS.json"
        subprocess.run(["g++", "-O3", "-std=c++17", str(cpp), *lapack_flags, "-o", str(exe)], check=True)
        subprocess.run([str(exe), str(out_json)], check=True, cwd=ROOT)
        gen = json.loads(out_json.read_text())
        gen_models = {m["name"]: m for m in gen["models"]}
        ref_models = {m["name"]: m for m in ref["models"]}
        assert set(gen_models) == set(ref_models)
        for name in ref_models:
            da_gen = float(gen_models[name]["D_A"])
            da_ref = float(ref_models[name]["D_A"])
            assert abs(da_gen - da_ref) < 1e-6, f"Mismatch for {name}: {da_gen} vs {da_ref}"
        assert len(gen["ablation2_homogenize_graph"]) == len(ref["ablation2_homogenize_graph"])
        assert len(gen["ablation3_fold_barrier"]) == len(ref["ablation3_fold_barrier"])
        print("PASS: C++17 Morse universality & ablation check matched archived reference JSON.")


def main():
    p = argparse.ArgumentParser(description="Run analytical verification scripts.")
    p.add_argument("--with-cpp", action="store_true", help="Also compile and run C++17 Morse universality & ablation solver.")
    p.add_argument("--cpp-only", action="store_true", help="Run only the C++17 Morse universality & ablation solver check.")
    args = p.parse_args()

    if not args.cpp_only:
        for script in PYTHON_CHECKS:
            print(f"=== Running {script} ===")
            subprocess.run([sys.executable, str(ROOT / script)], check=True, cwd=ROOT)

    if args.with_cpp or args.cpp_only:
        run_cpp_ablation()


if __name__ == "__main__":
    main()
