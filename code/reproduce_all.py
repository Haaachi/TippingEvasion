"""Reproduce main figures (Figs. 1-6) and supplementary figures (Figs. S1-S5)."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Reproduce manuscript and SI figures.")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--si-only", action="store_true", help="Render only Supplementary Figures S1-S5 (pure stdlib Python).")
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

    if not args.si_only and not args.skip_main:
        run(ROOT / "code/reproduce_figures.py", "--figures", 1, 2, 3, 4, 5, 6, "--output", out / "main")
        run(ROOT / "code/plots/render_fig5_de_panels.py", "--output", out / "main/Figure_5/panels")

    run(ROOT / "code/plots/render_si_figures.py", "--output", out / "supplementary")
    print("Done. Outputs written to:", out)


if __name__ == "__main__":
    main()
