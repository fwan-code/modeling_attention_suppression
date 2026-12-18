# Trained recurrent neural networks (RNNs)

Continuous-time recurrent neural networks for transsaccadic spatial updating in transient, persistent and mixed stimulus conditions.

## Files

| File | Description |
| --- | --- |
| model.py | Source module for the original training RNN and stimulus-generation classes. |
| train.py | Training entry point; controls conditions, optimization, checkpoint and history output. |
| evaluation.py | Inference model, checkpoint loading, stimulus selection, attention fading and analysis helpers. |
| plot_figures.py | Manuscript RNN figures (Figures 3–6) from the trained models in results/. |
| suppression_analysis.py | Supplementary analysis, not in the manuscript: suppression versus baseline networks trained on persistent stimuli. |
| half_grid_test.py | Novel-position MSE evaluation across saved training epochs. |
| epoch_manipulations.py | Attention and suppression manipulations across training epochs. |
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

The table describes experimental conditions; select input pattern 0 (transient), 1 (persistent), or 2 (mixed), and toggle --attention/--no-attention and --suppression/--no-suppression. Other options: --epochs, --seed, --split-seed, --batch-size, --eval-interval, --output-root. Defaults are 900 epochs, seeds 10, batch size 64, evaluation interval 40 and output root runs/. Runs write cpkt_<condition>/ and img_<condition>/ folders directly under --output-root. Checkpoints are named rnn-<input_pattern><zero-based epoch>.pt (e.g. rnn-2880.pt for mixed epoch 880). The checkpoint folder contains config.json, split.json, mse_history.csv (epoch, train_mse, validation_mse, k) and k_history.csv (epoch, k). Existing output folders are never overwritten; choose a new --output-root for independent runs. Training loss and training MSE exclude the first 50 ms; validation MSE uses the full trial. History epoch indices are zero-based, as in the historical notebooks. Readers also accept historical test_mse and NumPy histories.

## Trained models in results/

results/ contains the models used for the manuscript figures: baseline_trans, attention_trans, baseline_mix and full. Each was trained with train.py (900 epochs, seed 10, split seed 10) on a SLURM cluster using train_all.sbatch at the repository root; training logs are in logs/. Each cpkt_<condition>/ folder holds checkpoints every 40 epochs plus the last (rnn-<pattern><epoch>.pt and final.pt), mse_history.csv, k_history.csv, config.json and split.json; img_<condition>/ holds the training curves.

The persistent-input models (baseline_pers, suppression_pers) are not included. Train them with --input-pattern 1 to run suppression_analysis.py and the suppression part of the epoch manipulation analysis.

These models replaced earlier notebook-trained checkpoints, which used a different train/validation split. The earlier checkpoints remain in the git history (commit 9b2c96a).

## Figure generation

From the repository root. Checkpoints and histories are read from `RESULTS_ROOT` (default `results/`, which is included in the repository), and figures are written to `FIGURES_ROOT` (default `figures/`).

```bash
export MPLBACKEND=Agg
python -m rnn.plot_figures --figure all    # manuscript Figures 3–6
python -m rnn.plot_figures --figure 3      # or 4, 5, 6
python -m rnn.suppression_analysis         # supplementary, not in the manuscript
python -m rnn.half_grid_test
python -m rnn.epoch_manipulations
```

Figure numbers follow the manuscript. Figures 1 and 2 are not produced here: Figure 1 is the model schematic, and Figure 2 is the handwired CANN simulation (see the [CANN README](../cann/README.md)).

| Output | Manuscript content | Required files under `RESULTS_ROOT` |
| --- | --- | --- |
| figure3.png | Attention-trained RNN with attention on and off; learned connectivity with and without attention training | cpkt_attention_trans/rnn-0880.pt, cpkt_baseline_trans/rnn-0880.pt |
| figure4.png | Sustained versus fading attention after saccade offset | cpkt_attention_trans/rnn-0880.pt |
| figure5.png | Full model with attention and suppression ablations; full versus baseline connectivity | cpkt_full/rnn-2880.pt, cpkt_baseline_mix/rnn-2880.pt |
| figure6.png | Suppression parameter k and training/validation MSE, full versus baseline | cpkt_full and cpkt_baseline_mix histories: mse_history.csv, plus k_history.csv or epoch_history.npy and k_history.npy |
| suppression_analysis.png | Supplementary: suppression versus baseline networks trained on persistent stimuli (previously Figure 4 in this script) | cpkt_suppression_pers/rnn-1880.pt and histories, cpkt_baseline_pers/rnn-1880.pt and mse_history.csv (not currently in results/) |

The epoch manipulation analysis uses epochs 120, 240, 480 and 880 of cpkt_suppression_pers, cpkt_attention_trans and cpkt_full by default, and skips any model whose folder is missing. Half-grid testing discovers all available checkpoints in the enabled condition folders (by default cpkt_full and cpkt_baseline_mix). Historical and new history formats are supported as described above. The half-grid evaluation uses 49 novel positions and two directions: 98 unique trials in transient-only or persistent-only conditions and 196 in mixed conditions. It reports full-window and post-delay MSE.
