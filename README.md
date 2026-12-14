# Modeling the Roles of Attention and Saccadic Suppression in Transsaccadic Spatial Updating

Research code for a handwired continuous attractor neural network (CANN) and trained recurrent neural networks (RNNs), investigating the roles of attention and saccadic suppression in transsaccadic spatial updating.

**Status:** Private, publication preparation. Historical figure reproduction and author review are pending.

## Repository organization

| Directory | Contents |
| --- | --- |
| [cann/](cann/README.md) | Handwired CANN model, simulation and plotting |
| [rnn/](rnn/README.md) | RNN training, inference, figure generation and half-grid evaluation |
| [docs/](docs/README.md) | Reproduction instructions, checkpoint mapping and release checklist |

## Installation

From the repository root, using Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependency versions are provisional until the reproduction environment is validated.

## Handwired CANN

```bash
MPLBACKEND=Agg python -m cann.plot
```

The CANN does not require trained weights.

## RNN training

After restoring/verifying the training model module, the intended command is:

```bash
MPLBACKEND=Agg python -m rnn.train --condition full --epochs 2000 --seed 0
```

See [RNN documentation](rnn/README.md) for the proposed condition presets and output paths. Newly trained models are not substitutes for historical checkpoints when reproducing reported results.

## RNN figure reproduction and evaluation

Place historical checkpoints and histories in results/ or set RESULTS_ROOT to their location:

```bash
export RESULTS_ROOT=/path/to/historical/results
export MPLBACKEND=Agg
python -m rnn.plot_figures --figure all
python -m rnn.half_grid_test
```

Use --figure 2, 3, 4, 5 or 6 to select an individual figure. FIGURES_ROOT defaults to figures/. See [reproduction notes](docs/reproduction.md) for required checkpoints and histories.

## Reproducibility status

The scripts are extracted from the original research notebooks. End-to-end numerical equivalence has not yet been verified. Historical checkpoints are not bundled. The documentation audit could not retrieve rnn/training_model.py or rnn/epoch_manipulations.py; the optional CANN panel assembly script was also unavailable. See the release checklist before using this repository as a definitive reproduction package.

## Citation and license

Citation metadata and software licensing will be finalized with the authors before public release. No publication DOI or software license is asserted at this stage.
