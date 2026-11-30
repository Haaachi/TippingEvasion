# Figure 5 rendering inputs

Current Figure 5: full RGG and local magnification; mean abundance and amplitude; exact equilibrium sections on the two sides of the Morse organizer.

`network.npz` retains node order and the unweighted adjacency. `local_morse_slices.json` retains full states, stability, residuals, critical coordinates and fold certificates. `organizer_morse.json` defines the projection and organizer. `MEAN_ABUNDANCE_ENSEMBLE.csv` contains the accepted same-theta means and display mask; its JSON companion records the exact source histories and averaging protocol. Input hashes and original computation scripts are in `PROVENANCE.json`.

Reproduce: `env/py code/reproduce_figures.py --figures 5 --output /chosen/output`.

The old entrance/terminal correlation results remain in `../rgg_paths/` as research evidence; they are no longer the plotted contents of Figure 5.
