"""Paths for an isolated figure-rendering workspace, set by reproduce_figures.py."""
import os
from pathlib import Path

if 'TIPPING_FIGURE_WORK' not in os.environ:
    raise RuntimeError('Run code/reproduce_figures.py; do not run a panel script directly.')
WORK=Path(os.environ['TIPPING_FIGURE_WORK']).resolve()
FIGURE_WORK=WORK/'Computation/campaigns/paper_closure_12h_20261014/figures'
FIGURE_WORK.mkdir(parents=True,exist_ok=True)
