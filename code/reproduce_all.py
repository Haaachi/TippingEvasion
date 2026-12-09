"""Reproduce main figures (Figs. 1-6) and supplementary figures (Figs. S1-S10)."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Reproduce manuscript and SI figures.")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--si-only", action="store_true", help="Render only pure-stdlib SI figures (S1, S2, S3, S5, S6).")
    parser.add_argument("--all-si", action="store_true", help="Render all ten SI figures S1-S10 (requires NumPy/SciPy/Matplotlib for S4, S7-S10).")
    parser.add_argument("--fig5-de-only", action="store_true", help="Render only Figure 5d,e local Morse panels (pure stdlib Python).")
    parser.add_argument("--skip-main", action="store_true", help="Skip main figures 1-6 that require NumPy/SciPy/Matplotlib.")
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def run(*cmd_args):
        subprocess.run([sys.executable, *map(str, cmd_args)], check=True, cwd=ROOT)

    if args.fig5_de_only:
        run(ROOT / "code/plots/render_fig5_de_panels.py", "--output", out / "main/Figure_5/panels")
        return

    if not args.si_only and not args.all_si and not args.skip_main:
        run(ROOT / "code/reproduce_figures.py", "--figures", 1, 2, 3, 4, 5, 6, "--output", out / "main")
        run(ROOT / "code/plots/render_fig5_de_panels.py", "--output", out / "main/Figure_5/panels")

    si_out = out / "supplementary"
    run(ROOT / "code/plots/render_si_figures.py", "--output", si_out)
    if not args.si_only:
        for script in (
            "code/plots/render_si_star_orientation_scaling.py",
            "code/plots/render_si_fig6_bifurcations.py",
            "code/plots/render_si_s8_theta_end.py",
            "code/plots/render_si_s9_surviving_fraction.py",
            "code/plots/render_si_s10_terminal_mechanisms.py",
        ):
            run(ROOT / script, "--output-dir", si_out)
    print("Done. Outputs written to:", out)


if __name__ == "__main__":
    main()
