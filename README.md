# Modeling the Roles of Attention and Saccadic Suppression in Transsaccadic Spatial Updating

Research code for a handwired continuous attractor neural network (CANN) and trained recurrent neural networks (RNNs).

**Status:** private publication-preparation repository; historical figure reproduction and author review are pending.

## Setup

From the repository root, with Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
````

## Handwired CANN

```bash
MPLBACKEND=Agg python -m cann.plot
````

## Train RNNs

```bash
MPLBACKEND=Agg python -m rnn.train --condition full --epochs 2000 --seed 0
````

Conditions: baseline_trans, baseline_pers, baseline_mix, attention_trans, suppression_pers, full. New runs are stored in runs/ by default, distinct from historical results. For a short diagnostic run set --epochs 1. A new seeded run is not claimed to reproduce the historical trained weights.

## Reproduce trained-RNN figures and analyses

Copy the historical checkpoint folders and histories into results/ or set RESULTS_ROOT to their location. Set FIGURES_ROOT to change output location.

```bash
export RESULTS_ROOT=/path/to/original/Results
export MPLBACKEND=Agg
python -m rnn.plot_figures --figure all
python -m rnn.epoch_manipulations
python -m rnn.half_grid_test
````

Use --figure 2 (or 3, 4, 5, 6) for individual figures. The half-grid and epoch scripts expose original experiment settings at the top of the file.

See [reproduction notes](docs/reproduction.md) for source provenance, historical checkpoint naming, required files, and outstanding release checks. No trained weights or private Drive paths are committed. Citation and license will be added after author approval.
