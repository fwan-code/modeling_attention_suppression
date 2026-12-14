# Trained recurrent neural networks (RNNs)

Continuous-time recurrent neural networks for transsaccadic spatial updating in transient, persistent and mixed stimulus conditions.

## Files

| File | Description |
| --- | --- |
| training_model.py | Intended source module for the original training RNN and stimulus-generation classes. |
| train.py | Training entry point; controls conditions, optimization, checkpoint and history output. |
| evaluation.py | Inference model, checkpoint loading, stimulus selection, attention fading and analysis helpers. |
| plot_figures.py | Manuscript RNN figure generation using historical checkpoints. |
| half_grid_test.py | Novel-position MSE evaluation across saved training epochs. |
| __init__.py | Python package marker. |

The training and inference model definitions are kept separate to preserve original notebook behavior. The half-grid evaluator also retains its original model definition.

## Training

From the repository root:

```bash
MPLBACKEND=Agg python -m rnn.train --condition full --epochs 2000 --seed 0
```

| Condition | Stimulus | Attention | Suppression |
| --- | --- | --- | --- |
| baseline_trans | Transient | Off | Off |
| attention_trans | Transient | On | Off |
| baseline_pers | Persistent | Off | Off |
| suppression_pers | Persistent | Off | On |
| baseline_mix | Mixed | Off | Off |
| full | Mixed | On | On |

These are proposed CLI presets inferred from the source notebooks, not verified historical training invocations. Additional arguments: --eval-interval, --results-root, --seed and --epochs. New outputs are written to runs/ by default.

## Figure generation

```bash
export RESULTS_ROOT=/path/to/historical/results
export MPLBACKEND=Agg
python -m rnn.plot_figures --figure 2
python -m rnn.plot_figures --figure all
python -m rnn.half_grid_test
```

FIGURES_ROOT defaults to figures/. Figure generation requires the original checkpoints and histories listed in [reproduction notes](../docs/reproduction.md). The half-grid evaluation uses 49 novel positions, two directions and two task slots (196 trials); the two task slots are duplicates in single-paradigm conditions. It reports full-window and post-delay MSE.

## Current status

The scripts are publication-preparation extracts, not a validated release. At the documentation audit, training_model.py could not be fetched from the repository and epoch_manipulations.py was absent. Training therefore requires restoring/verifying the training source module first. Original weights are not bundled. No claim of numerical equivalence or successful end-to-end execution is made.
