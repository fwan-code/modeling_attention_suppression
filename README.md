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

To train the corrected unique-trial RNN:

```bash
MPLBACKEND=Agg python -m rnn.train --input-pattern 2 --attention --suppression --epochs 900 --seed 10 --split-seed 10
```

See [RNN documentation](rnn/README.md) for the condition flags, unique-trial splits and output paths. Newly trained models are not substitutes for historical checkpoints when reproducing reported results.

## RNN figure reproduction and evaluation

Place historical checkpoints and histories in results/ or set RESULTS_ROOT to their location:

```bash
export RESULTS_ROOT=/path/to/historical/results
export MPLBACKEND=Agg
python -m rnn.plot_figures --figure all
python -m rnn.half_grid_test
python -m rnn.epoch_manipulations
```

Use --figure 2, 3, 4, 5 or 6 to select an individual figure. FIGURES_ROOT defaults to figures/. See [reproduction notes](docs/reproduction.md) for required checkpoints and histories.

## Reproducibility status

The scripts are extracted from the original research notebooks. End-to-end numerical equivalence has not yet been verified. Historical checkpoints are not bundled. The corrected training implementation is in rnn/model.py and rnn/train.py; historical plotting scripts retain their original checkpoint conventions. See the release checklist before using this repository as a definitive reproduction package.

## Citation and license

See [CITATION.cff](CITATION.cff) for software citation and [LICENSE](LICENSE) for the MIT license. Paper DOI is pending.
