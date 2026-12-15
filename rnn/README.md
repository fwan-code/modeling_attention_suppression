# Trained recurrent neural networks (RNNs)

Continuous-time recurrent neural networks for transsaccadic spatial updating in transient, persistent and mixed stimulus conditions.

## Files

| File | Description |
| --- | --- |
| model.py | Source module for the original training RNN and stimulus-generation classes. |
| train.py | Training entry point; controls conditions, optimization, checkpoint and history output. |
| evaluation.py | Inference model, checkpoint loading, stimulus selection, attention fading and analysis helpers. |
| plot_figures.py | Manuscript RNN figure generation using historical checkpoints. |
| half_grid_test.py | Novel-position MSE evaluation across saved training epochs. |
| __init__.py | Python package marker. |

The training and inference model definitions are kept separate to preserve original notebook behavior. The half-grid evaluator also retains its original model definition.

## Training

From the repository root:

```bash
MPLBACKEND=Agg python -m rnn.train --input-pattern 2 --attention --suppression --epochs 900 --seed 10 --split-seed 10
```

| Condition | Stimulus | Attention | Suppression |
| --- | --- | --- | --- |
| baseline_trans | Transient | Off | Off |
| attention_trans | Transient | On | Off |
| baseline_pers | Persistent | Off | Off |
| suppression_pers | Persistent | Off | On |
| baseline_mix | Mixed | Off | Off |
| full | Mixed | On | On |

The table describes experimental conditions; select input pattern 0 (transient), 1 (persistent), or 2 (mixed), and toggle --attention/--no-attention and --suppression/--no-suppression. Other options: --epochs, --seed, --split-seed, --batch-size, --eval-interval, --output-root. Defaults are 900 epochs, seeds 10, batch size 64, evaluation interval 40 and output root results/. Each run has a timestamped directory with config.json, split.json, checkpoints/, figures/, mse_history.csv and k_history.csv.

## Figure generation

```bash
export RESULTS_ROOT=/path/to/historical/results
export MPLBACKEND=Agg
python -m rnn.plot_figures --figure 2
python -m rnn.plot_figures --figure all
python -m rnn.half_grid_test
python -m rnn.epoch_manipulations
```

FIGURES_ROOT defaults to figures/. Figure generation requires the original checkpoints and histories listed in [reproduction notes](../docs/reproduction.md). The half-grid evaluation uses 49 novel positions, two directions and two task slots (196 trials); the two task slots are duplicates in single-paradigm conditions. It reports full-window and post-delay MSE.

## Current status

The scripts are publication-preparation extracts, not a validated release. The corrected training code uses 100 unique trials for single conditions and 200 for mixed; 10 of 100 position-direction pairs are held out, with both mixed-condition trials assigned to the same split. This gives 90/10 or 180/20 training/validation trials, with each training trial presented once per epoch. Both logged MSE metrics exclude the initial 50 ms. New checkpoints use zero-based rnn-{epoch:04d}.pt filenames, while history epochs count completed epochs. Historical figure scripts retain their old checkpoint and history conventions; new runs are not drop-in replacements. Original weights are not bundled. No claim of numerical equivalence or successful end-to-end execution is made.
