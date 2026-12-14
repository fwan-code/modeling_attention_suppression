# Handwired continuous attractor neural network (CANN)

This folder contains the proof-of-principle model for transsaccadic spatial updating, extracted from the original misloc_trans notebook.

## Files

| File | Description |
| --- | --- |
| model.py | CANN1D: symmetric and CD-dependent asymmetric recurrent connectivity, external visual input, attention, saccadic suppression and temporal integration. |
| plot.py | Original simulation parameters and routines for generating activity and connectivity plots. |
| __init__.py | Python package marker. |

## Run

From the repository root, install dependencies using the root README, then run:

```bash
MPLBACKEND=Agg python -m cann.plot
```

The script is designed to save cann_activity.png, cann_connectivity.png and cann_composite.png under figures/. Set FIGURES_ROOT to override the output directory.

The CANN uses hand-specified connectivity rather than trained checkpoints. The simulation settings are in plot.py. The model equations have not been intentionally changed during extraction, but numerical equivalence and execution of the refactored plotting script still require validation.

See [reproduction notes](../docs/reproduction.md) for provenance and release checks.
