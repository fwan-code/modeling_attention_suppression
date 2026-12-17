"""CANN simulations with RNN-style dynamic attention.

Companion to cann/plot.py (the original notebook figures, kept unchanged).
Uses CANN1D from cann/model_attention.py.

Main figure (cann_attention_composite.png), "both reduced" version:
    Original      : original Jsym and Jasy, no attention.
    Reduced       : Jsym and Jasy both x0.7, no attention. The bump is not
                    sustained and the shift is too small.
    + attention   : same reduced network with a Gaussian gain centered on the
                    most active unit at each step, applied to all recurrent
                    input (direct analogue of RNNNet). The bump is sustained
                    and the shift matches the original.

Supplementary figure (cann_attention_composite_sym.png), "symmetric only":
    Reduced       : only Jsym x0.7 (as in plot.py).
    + attention   : gain applied to the symmetric recurrence only, so the
                    CD-driven shift is not amplified.

Attention amplitudes were chosen so the reduced + attention bump decays at the
same rate as the original (ratio of peak activity at the end of the trial to
peak activity at t = 150 ms, found by bisection).
"""

import os
from pathlib import Path

import easydict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .model_attention import CANN1D

FIGURES_ROOT = Path(os.environ.get("FIGURES_ROOT", "figures")).expanduser().resolve()


# ============================================================
# Model parameters (same as cann/plot.py, plus attention settings)
# ============================================================

args = easydict.EasyDict({
    "totX": 100, "Nx": 100,                    # space: -50..49 deg, 1 deg/unit
    "totT": 345, "dt": 1, "tau": 30,           # time (ms)
    "sacOn": 160, "sacDur": 50, "sacAmp": 25,  # saccade (ms, ms, deg)
    "excSigma": 7, "inhSigma": 7.8,            # Mexican-hat widths (deg)
    "excAmp": 0.8, "inhAmp": 0.684,            # Mexican-hat strengths
    "inputSigma": 5, "inputAmp": 0.5,          # visual input
    "x0": 6, "e0": -6,                         # stimulus / eye position (deg)
    "cdSigma": 60, "cdAmp": 0.97, "cdShift": 0,  # corollary discharge
    "respDelay": 0,
    "cdk": 0,                                  # saccadic suppression off
    "gammaShape": 6, "gammaScale": 8,
    "attMode": "fixed", "attScope": "full",
    "attSigma": 8, "attAmp": 0,                # attention off by default
    "probeOn": 0,
})

SCALE_FACTOR = 0.7     # weight reduction factor in the "reduced" networks
ATT_SIGMA = 15         # deg; same width as the trained RNN (sigma_att = 15)
ATT_AMP_BOTH = 0.43    # both-reduced version, attention on all recurrent input
ATT_AMP_SYM = 0.44     # symmetric-only version

INPUT_ON, INPUT_OFF = 0, 50    # stimulus presentation window (ms)


def run_cann(scale_sym=1.0, scale_asy=1.0, att_amp=0.0, att_scope="full"):
    """Simulate one network and return the CANN1D object."""
    a = easydict.EasyDict(dict(args))
    if att_amp != 0:
        a.attMode = "dynamic"
        a.attScope = att_scope
        a.attAmp = att_amp
        a.attSigma = ATT_SIGMA
    cann = CANN1D(a)
    cann.x1 = cann.x0
    cann.Jsym = scale_sym * cann.Jsym
    cann.Jasy = scale_asy * cann.Jasy
    cann.runCann(input_on=INPUT_ON, input_off=INPUT_OFF)
    return cann


def measure_updating_amplitude(cann, pre_time=-50, post_time=100):
    """Center-of-mass displacement between two times relative to saccade onset (ms)."""
    pre_idx = int(round((cann.sacOn + pre_time) / cann.dt))
    post_idx = int(round((cann.sacOn + post_time) / cann.dt))

    def decode(activity):
        total = activity.sum()
        return np.nan if total <= 0 else (cann.xs * activity).sum() / total

    pre, post = decode(cann.snapshots[pre_idx]), decode(cann.snapshots[post_idx])
    return pre, post, post - pre


def report(name, cann):
    pre, post, disp = measure_updating_amplitude(cann)
    print(f"{name:<34s} pre {pre:6.2f}°  post {post:7.2f}°  shift {abs(disp):5.2f}°  "
          f"peak t=150 ms {cann.snapshots[150].max():.3f}  end {cann.snapshots[-1].max():.3f}")


def plot_cann_figure(cann_original, cann_reduced, maps, titles, bottom_labels, legend_reduced):
    """Panel A: connection profiles. Panel B: activity maps (time x position)."""
    cmap = "viridis"
    linewidth = 1.3

    fig = plt.figure(figsize=(15, 4.5), constrained_layout=True)
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 2], wspace=0.18)

    # A. Connection profiles of the center unit
    axA = fig.add_subplot(outer[0, 0])
    mid_idx = cann_original.Nx // 2
    x_conn = cann_original.xs - cann_original.xs[mid_idx]

    # Original weights dashed, reduced weights solid
    axA.plot(x_conn, cann_original.Jsym[mid_idx], color="tab:red", linewidth=linewidth, linestyle="--")
    axA.plot(x_conn, cann_reduced.Jsym[mid_idx], color="tab:red", linewidth=linewidth, linestyle="-")
    axA.plot(x_conn, cann_original.Jasy[mid_idx], color="tab:blue", linewidth=linewidth, linestyle="--")
    axA.plot(x_conn, cann_reduced.Jasy[mid_idx], color="tab:blue", linewidth=linewidth, linestyle="-")

    handlesA = [
        Line2D([0], [0], color="black", linewidth=linewidth, linestyle="--", label="Original"),
        Line2D([0], [0], color="black", linewidth=linewidth, linestyle="-", label=legend_reduced),
    ]
    axA.legend(handles=handlesA, frameon=False, loc="upper right")
    axA.axhline(0, color="0.35", linewidth=1)
    axA.set_xlim(-50, 50)
    axA.set_xticks([-50, -25, 0, 25, 50])
    axA.set_xlabel("Preferred-position difference (deg)")
    axA.set_ylabel("Connection strength")
    axA.text(-0.15, 1.08, "A", transform=axA.transAxes, fontsize=16, fontweight="bold", va="top")

    # B. Activity maps
    gsB = outer[0, 1].subgridspec(1, len(maps), wspace=0.06)
    vmax = max(np.nanmax(m) for m in maps)

    rel_ticks = np.array([-150, -100, -50, 0, 50, 100, 150])
    abs_ticks = rel_ticks + cann_original.sacOn
    valid = (abs_ticks >= 0) & (abs_ticks < cann_original.Nt)
    rel_ticks, abs_ticks = rel_ticks[valid], abs_ticks[valid]

    axesB = []
    for j, (data, title, bottom) in enumerate(zip(maps, titles, bottom_labels)):
        ax = fig.add_subplot(gsB[0, j])
        axesB.append(ax)
        im = ax.imshow(data, aspect="auto", origin="upper", cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_yticks(abs_ticks)
        ax.set_yticklabels(rel_ticks if j == 0 else [])
        n_pos = data.shape[1]
        ax.set_xlim(0, n_pos)
        ax.set_xticks([0, n_pos / 2, n_pos])
        ax.set_xticklabels([-50, 0, 50])
        if bottom:
            ax.set_xlabel(bottom, fontsize=11, fontweight="bold", labelpad=6)
        ax.axhline(cann_original.sacOn, color="white", linestyle="--", linewidth=linewidth)
        ax.axhline(cann_original.sacOff, color="white", linestyle="--", linewidth=linewidth)

    axesB[0].text(-0.28, 1.08, "B", transform=axesB[0].transAxes,
                  fontsize=16, fontweight="bold", va="top")

    fig.canvas.draw()
    left_B = axesB[0].get_position().x0
    right_B = axesB[-1].get_position().x1
    bottom_B = axesB[0].get_position().y0
    top_B = axesB[0].get_position().y1

    # Shared x-axis label below the per-panel condition labels
    renderer = fig.canvas.get_renderer()
    lowest = min(ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y0
                 for ax in axesB)
    fig.text((left_B + right_B) / 2, lowest - 0.02, "Retinotopic position (deg)",
             ha="center", va="top")
    fig.text(left_B - 0.045, (bottom_B + top_B) / 2, "Time from saccade onset (ms)",
             ha="center", va="center", rotation=90)
    cax = fig.add_axes([right_B + 0.008, bottom_B, 0.008, top_B - bottom_B])
    fig.colorbar(im, cax=cax)

    return fig


if __name__ == "__main__":
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)

    cann_original = run_cann()

    # Main version: Jsym and Jasy both reduced; attention on all recurrent input
    cann_reduced = run_cann(SCALE_FACTOR, SCALE_FACTOR)
    cann_reduced_att = run_cann(SCALE_FACTOR, SCALE_FACTOR, ATT_AMP_BOTH, "full")

    # Supplementary version: only Jsym reduced; attention on symmetric recurrence only
    cann_sym = run_cann(SCALE_FACTOR, 1.0)
    cann_sym_att = run_cann(SCALE_FACTOR, 1.0, ATT_AMP_SYM, "sym")

    print("Shift = center-of-mass displacement from 50 ms before to 100 ms after saccade onset")
    report("Original", cann_original)
    print("-- Both reduced (main) --")
    report("Reduced (Jsym, Jasy x0.7)", cann_reduced)
    report(f"  + attention (A={ATT_AMP_BOTH}, full)", cann_reduced_att)
    print("-- Symmetric only (supplementary) --")
    report("Reduced (Jsym x0.7)", cann_sym)
    report(f"  + attention (A={ATT_AMP_SYM}, sym)", cann_sym_att)

    # Spatial range shown, matching the trained RNN
    pos_mask = (cann_original.xs >= -50) & (cann_original.xs <= 50)
    titles = ["Input", "Actual output", "Actual output", "Actual output"]
    bottom_labels = [None, "Original weights", "Reduced weights",
                     "Reduced weights\nwith attention"]

    for out_name, reduced, reduced_att, legend in [
        ("cann_attention_composite.png", cann_reduced, cann_reduced_att, "Reduced"),
        ("cann_attention_composite_sym.png", cann_sym, cann_sym_att, "Reduced (Jsym)"),
    ]:
        maps = [cann_original.input[:, pos_mask],
                cann_original.snapshots[:, pos_mask],
                reduced.snapshots[:, pos_mask],
                reduced_att.snapshots[:, pos_mask]]
        fig = plot_cann_figure(cann_original, reduced, maps, titles, bottom_labels, legend)
        fig.savefig(FIGURES_ROOT / out_name, dpi=300, bbox_inches="tight")
        plt.close(fig)
