# Reproduction notes

## Source provenance

| Source notebook | Intended repository destination |
| --- | --- |
| misloc_trans.ipynb | cann/model.py, cann/plot.py; optional panel assembly |
| Model Training Code.ipynb | rnn/training_model.py, rnn/train.py |
| Unified_RNN_Figures.ipynb | rnn/evaluation.py, rnn/plot_figures.py |
| Half_Grid_Test_MSE.ipynb | rnn/half_grid_test.py |
| Unified_RNN_Attention_Suppression_Full_by_Epoch.ipynb | Planned epoch manipulation script |

The original notebooks are retained outside this repository. The extraction was intended to preserve scientific calculations, with changes to packaging, paths, command-line configuration and saving figures. Numerical equivalence is not yet established.

## Environment

Use Python 3.10+ and install requirements.txt from the repository root. This version list is provisional, not an exact lockfile. Record Python, NumPy, SciPy, PyTorch, Matplotlib, pandas and hardware/CUDA versions after successful reproduction.

## Historical checkpoints

Set RESULTS_ROOT to the directory containing the historical checkpoint folders. Do not replace historical weights with new training results when reproducing the published figures.

| Folder | Checkpoint | Condition |
| --- | --- | --- |
| cpkt_baseline_trans | rnn-0880.pt | Transient baseline |
| cpkt_attention_trans | rnn-0880.pt | Transient attention |
| cpkt_baseline_pers | rnn-1880.pt | Persistent baseline |
| cpkt_suppression_pers | rnn-1880.pt | Persistent suppression |
| cpkt_baseline_mix | rnn-2880.pt | Mixed baseline |
| cpkt_full | rnn-2880.pt | Mixed full |

Checkpoint names concatenate the input-pattern code (0, 1 or 2) and the zero-based epoch index; rnn-2880.pt refers to pattern 2, epoch 880, not epoch 2880. History-based figures also require the original mse_history.csv, k_history.npy and epoch_history.npy as applicable. Half-grid evaluation discovers saved epochs in its enabled folders. Earlier saved weights are required for epoch-by-epoch comparisons.

Historical weights and histories have not yet been archived with the repository. A release should include a manifest of exact files, hashes, provenance and a durable download location. Only load checkpoints from trusted sources.

## Generalization metrics

The half-grid test evaluates 25.5, 26.5, ..., 73.5 stimulus indices across two directions and two task slots (196 trials). Single-paradigm conditions duplicate the task slots; mixed conditions include both paradigms. Full-window MSE corresponds to the validation loss window; post-delay MSE excludes the first 50 time steps and corresponds to the training loss window. The old logged test_mse column is validation on the integer-grid training dataset split, not the novel-position test. Logged loss and saved checkpoint scores may represent different minibatch snapshots.

## Before public release

- Restore or verify rnn/training_model.py, and check the missing epoch-manipulation and optional panel-assembly files.
- Run syntax/import tests, CANN simulation, short training runs and all figure scripts.
- Compare outputs against the original notebooks using identical historical checkpoints and inputs.
- Confirm exact historical seeds, hyperparameters, figure numbering and condition flags with the authors; do not assume newly introduced presets are the historical settings.
- Pin the validated dependency versions and document hardware.
- Archive checkpoints, histories and any figure assets needed to regenerate the manuscript.
- Confirm software authorship, copyright holders, third-party code permissions and the chosen software license.
- Add the final CITATION.cff and paper DOI when available; tag a validated release.

Generated files are excluded by .gitignore. This does not remove previously tracked files. Intentionally published assets should be archived separately or explicitly allowlisted after review.
