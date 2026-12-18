# Modeling the Roles of Attention and Saccadic Suppression in Transsaccadic Spatial Updating

Research code for a handwired continuous attractor neural network (CANN) and trained recurrent neural networks (RNNs), investigating the roles of attention and saccadic suppression in transsaccadic spatial updating.

**Status:** Private, publication preparation. Author review is pending.

## Repository organization

| Directory | Contents |
| --- | --- |
| [cann/](cann/README.md) | Handwired CANN model, simulation and plotting (original and attention versions) |
| [rnn/](rnn/README.md) | RNN training, inference, figure generation and half-grid evaluation |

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
MPLBACKEND=Agg python -m cann.plot            # original notebook figures
MPLBACKEND=Agg python -m cann.plot_attention  # manuscript Figure 2: reduced-weight networks with RNN-style attention
MPLBACKEND=Agg python -m cann.plot_figure1    # manuscript Figure 1
```

The CANN does not require trained weights. cann/model.py and cann/plot.py are the original notebook versions; cann/model_attention.py and cann/plot_attention.py add attention centered on the activity bump, as in the RNN. See the [CANN README](cann/README.md) for the differences.

## RNN training

To train the corrected unique-trial RNN:

```bash
MPLBACKEND=Agg python -m rnn.train --input-pattern 2 --attention --suppression --epochs 900 --seed 10 --split-seed 10
```

See [RNN documentation](rnn/README.md) for the condition flags, unique-trial splits and output paths. New runs are written to runs/ by default. The trained models used for the manuscript figures are in results/; they were trained with this script on a SLURM cluster using train_all.sbatch (logs in logs/). Earlier notebook-trained checkpoints were replaced and remain available in the git history (commit 9b2c96a).

## RNN figure reproduction and evaluation

Checkpoints and histories are read from results/ (set RESULTS_ROOT to use another location):

```bash
export MPLBACKEND=Agg
python -m rnn.plot_figures --figure all    # manuscript Figures 3–6
python -m rnn.suppression_analysis         # supplementary analysis, not in the manuscript
python -m rnn.half_grid_test
python -m rnn.epoch_manipulations
```

Use --figure 3, 4, 5 or 6 to select an individual figure; numbering follows the manuscript. Figure 2 is the handwired CANN simulation. FIGURES_ROOT defaults to figures/. See the [RNN README](rnn/README.md) for the checkpoints and histories each output requires.

## Citation and license

See [CITATION.cff](CITATION.cff) for software citation and [LICENSE](LICENSE) for the MIT license. Paper DOI is pending.
