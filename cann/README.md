# Handwired continuous attractor neural network (CANN)

This folder contains the proof-of-principle model for transsaccadic spatial updating. It has two versions side by side:

- **Original**: the model and figures extracted from the misloc_trans notebook, kept unchanged.
- **Attention**: a copy of the model with an RNN-style attention mechanism added, and new figures showing that attention can rescue a weakened network.

## Files

| File | Version | Description |
| --- | --- | --- |
| model.py | Original | CANN1D: symmetric and CD-dependent asymmetric recurrent connectivity, external visual input, attention, saccadic suppression and temporal integration. |
| plot.py | Original | Original simulation parameters and routines for the activity, connectivity and composite plots. |
| model_attention.py | Attention | CANN1D from model.py plus dynamic, RNN-style attention. With default settings it reproduces model.py exactly. |
| plot_attention.py | Attention | Simulations and figures for the reduced-weight networks with and without attention (manuscript Figure 2). |
| plot_figure1.py | Attention | Manuscript Figure 1: schematic, original connection profiles (Figure 2A without the reduced curves) and CD time course. |
| assets/figure1A_schematic.png | | Circuit schematic used as Figure 1A. |
| \_\_init\_\_.py | | Python package marker. |

## Run

From the repository root, install dependencies using the root README, then run:

```bash
MPLBACKEND=Agg python -m cann.plot            # original figures
MPLBACKEND=Agg python -m cann.plot_attention  # attention figures (manuscript Figure 2)
MPLBACKEND=Agg python -m cann.plot_figure1    # manuscript Figure 1
```

Figures are saved under figures/. Set FIGURES_ROOT to override the output directory. The two scripts write different file names and do not overwrite each other.

| Script | Output |
| --- | --- |
| plot.py | cann_activity.png, cann_connectivity.png, cann_composite.png |
| plot_attention.py | cann_attention_composite.png (main, manuscript Figure 2), cann_attention_composite_sym.png (supplementary) |
| plot_figure1.py | figure1.png |

The CANN uses hand-specified connectivity rather than trained checkpoints. The simulation settings are in each plotting script.

## Original version (model.py, plot.py)

The network dynamics are

    tau * du/dt = -u + J(t) r + suppress(t) I(t),    r = max(u, 0)
    J(t) = Jsym - CD(t) * Jasy

where Jsym is a Mexican-hat profile that holds the activity bump in place, and Jasy is its spatial derivative, which shifts the bump while the corollary discharge (CD) is on. plot.py compares the original network with one whose Jsym is reduced to 0.7 of its strength, where the bump is not sustained.

The model equations have not been intentionally changed during extraction. Known limitations of the original code:

- Its attention option (attAmp > 0) uses fixed attentional loci, is switched off around the saccade, and refers to an undefined variable sacAmp, so it fails if enabled. The figures use attAmp = 0.
- The "With Attention" and "Without Attention" titles in cann_activity.png actually show the original and reduced-weight networks, both without attention. cann_composite.png labels them correctly.

## Attention version (model_attention.py, plot_attention.py)

### Attention mechanism

model_attention.py adds attMode = "dynamic", which mirrors the attention in RNNNet (rnn/model.py). At every time step:

1. The attention center is the most active unit of the previous step: c = argmax r(t-1).
2. A Gaussian gain is built around it: g(x) = A * exp(-(x - c)^2 / (2 * sigma^2)), with sigma = 15 deg as in the trained RNN.
3. The gain scales the activity entering the recurrence: (1 + g) * r. The stored rate r and the visual input are not scaled.

attScope sets which recurrent pathway receives the gain:

| attScope | Recurrent input | Meaning |
| --- | --- | --- |
| "full" | J(t) [(1 + g) r] | Direct analogue of RNNNet: attention scales all recurrent input. |
| "sym" | Jsym [(1 + g) r] - CD(t) Jasy r | Attention strengthens only the connections that hold the bump; the CD-driven shift is not amplified. |

With attMode = "fixed" (default), the class is numerically identical to model.py. sacAmp is read from args (default 25 deg), so the fixed-locus mode no longer fails.

### Main figure: both reduced (cann_attention_composite.png)

The reduced network multiplies both Jsym and Jasy by 0.7. Attention uses attScope = "full" with A = 0.43.

| Network | Shift (deg) | Peak at 150 ms | Peak at end |
| --- | --- | --- | --- |
| Original | 25.2 | 0.766 | 0.688 |
| Reduced | 17.2 | 0.220 | 0.029 |
| Reduced + attention | 24.1 | 0.746 | 0.667 |

Without attention the bump fades and shifts too little. With attention it is sustained and the shift nearly matches the original.

### Supplementary figure: symmetric only (cann_attention_composite_sym.png)

As in plot.py, only Jsym is multiplied by 0.7. Attention uses attScope = "sym" with A = 0.44.

| Network | Shift (deg) | Peak at 150 ms | Peak at end |
| --- | --- | --- | --- |
| Original | 25.2 | 0.766 | 0.688 |
| Reduced | 28.6 | 0.213 | 0.022 |
| Reduced + attention | 24.5 | 0.765 | 0.686 |

In this version, attention with attScope = "full" sustains the bump but overshoots the shift (about 39 deg at sigma = 15), because the gain also amplifies the unreduced Jasy.

### Figure layout

Both attention figures share the same layout:

- Panel A shows the connection profiles of the center unit: Jsym in red, Jasy in blue, original weights dashed and reduced weights solid. In the supplementary figure Jasy is not reduced, so its dashed and solid curves overlap.
- Panel B shows activity over time (rows) and retinotopic position (columns). The first map is the visual input. The other three have "Actual output" as the first title line and the network below it ("Orig. weights", "Red. weights", or "Red. weights + Att", where Orig. = original, Red. = reduced and Att = attention).
- The white dashed lines mark saccade onset and offset.
- Font sizes are set so that, at the manuscript's print width (Figure 2), text matches the printed size of the RNN figures.

### Figure 1

plot_figure1.py builds manuscript Figure 1. Panel B is Figure 2A with the reduced curves removed: the same model run (run_cann in plot_attention.py), colors, line width, axis range and y-ticks, so the original connection profiles match between the two figures; they are drawn solid here because only one set of weights is shown. Panel C is the CD time course of the same model. Panel A is a static image of the circuit schematic.

### Notes

- Shift is the center-of-mass displacement of the bump from 50 ms before to 100 ms after saccade onset, as in plot.py.
- The attention amplitude A was chosen so the reduced + attention bump decays at the same rate as the original: the ratio of peak activity at the end of the trial to peak activity at 150 ms was matched by bisection.
- Above threshold the network is linear, so a fixed gain makes the bump either decay or grow. A changes bump strength sharply (about +/-10% in A moves the final peak from 0.49 to 0.92 in the main version) but the shift only slightly (under 1.5 deg).
- A is close to 1/0.7 - 1 = 0.43. Because the 15 deg attention field is wide compared with the bump, attention near the bump largely cancels the 0.7 reduction. Wider attention fields bring the shift even closer to the original (within 0.3 deg at sigma = 30 deg).
- The corollary discharge is a Gaussian with a 60 ms width, much longer than the 50 ms saccade. The bump starts moving about 100 ms before saccade onset and is still drifting slightly at the end of the trial, so the measured shift depends on the measurement window.
