"""Supplementary analysis: saccadic suppression with persistent input.

Not part of the manuscript. This was previously Figure 4 in rnn/plot_figures.py
and is unchanged apart from its function names and output file name.

Compares the network trained on persistent stimuli with learnable CD-dependent
suppression (cpkt_suppression_pers) against the baseline trained on the same
stimuli without suppression (cpkt_baseline_pers):
    Panel A: the suppression-trained network evaluated with suppression on/off
    Panel B: learned connectivity of the two networks
    Panels C-D: MSE and suppression-parameter (k) histories

Run from the repository root:
    MPLBACKEND=Agg python -m rnn.suppression_analysis

The persistent-input models are not currently in results/. Train them with
    python -m rnn.train --input-pattern 1 --suppression --output-root results
    python -m rnn.train --input-pattern 1 --no-suppression --output-root results

Requires, under RESULTS_ROOT (default results/):
    cpkt_suppression_pers/rnn-1880.pt, mse_history.csv, and k_history.csv
        (or epoch_history.npy and k_history.npy)
    cpkt_baseline_pers/rnn-1880.pt, mse_history.csv
Writes FIGURES_ROOT/suppression_analysis.png (default figures/).
"""

import os
from pathlib import Path

RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", "results")).expanduser().resolve()
FIGURES_ROOT = Path(os.environ.get("FIGURES_ROOT", "figures")).expanduser().resolve()

from .evaluation import *
from .evaluation import _activity_limits, _format_time_axis, _format_retino_axis

from matplotlib.lines import Line2D

def plot_suppression_analysis(
    vis_input, target, out_sup, out_no_sup,
    model_sup, model_no_sup,
    folder_sup, folder_no_sup,
    save=None
):
    fig = plt.figure(figsize=(15, 9), constrained_layout=True)

    outer = fig.add_gridspec(
        2, 2,
        width_ratios=[1, 1],
        height_ratios=[1, 1]
    )

    # ============================================================
    # A. Activity maps
    # ============================================================
    gsA = outer[0, 0].subgridspec(
        1, 5,
        width_ratios=[1, 1, 1, 1, 0.035],
        wspace=0.06
    )

    maps = [
        to_map(vis_input[:, 0, :TOT_N]),
        to_map(target),
        to_map(out_sup),
        to_map(out_no_sup)
    ]

    titles = [
        "Input",
        "Desired output",
        "Suppression ON",
        "Suppression OFF"
    ]

    vmin, vmax = _activity_limits(maps, ACTIVITY_CLIM)
    axesA = []

    for j, (data, title) in enumerate(zip(maps, titles)):
        ax = fig.add_subplot(gsA[0, j])
        axesA.append(ax)

        im = ax.imshow(
            data,
            aspect="auto",
            cmap=CMAP,
            vmin=vmin,
            vmax=vmax,
            origin="upper"
        )

        ax.set_title(title, fontsize=10)
        _format_retino_axis(ax)
        _format_time_axis(ax, data.shape[0])

        if j == 0:
            ax.set_ylabel("Time from saccade onset (ms)")
        else:
            ax.set_yticklabels([])
    # Shared x-axis label for Panel A
    left = axesA[0].get_position().x0
    right = axesA[-1].get_position().x1
    bottom = min(ax.get_position().y0 for ax in axesA)

    # Shared x-axis label for Panel A
    fig.canvas.draw()

    left = axesA[0].get_position().x0
    right = axesA[-1].get_position().x1
    bottom = axesA[0].get_position().y0

    fig.text(
        (left + right) / 2,
        bottom - 0.03,
        "Retinotopic position (deg)",
        ha="center",
        va="top"
    )

    cax = fig.add_subplot(gsA[0, 4])
    cbar = fig.colorbar(im, cax=cax)

    axesA[0].text(
        -0.28, 1.12, "A",
        transform=axesA[0].transAxes,
        fontsize=16, fontweight="bold",
        va="top"
    )

    # ============================================================
    # B. Connection profiles
    # ============================================================
    axB = fig.add_subplot(outer[0, 1])

    for model, ls in zip([model_sup, model_no_sup], ["-", "--"]):
        p = extract_connection_profiles(model)
        x = p["x"]
        meanS, _ = p["sym"]
        meanA, _ = p["cd_left"]

        axB.plot(x, meanS, color="tab:red", linestyle=ls, linewidth=1.3)
        axB.plot(x, meanA, color="tab:blue", linestyle=ls, linewidth=1.3)

    handlesB = [
        Line2D([0], [0], color="black", linestyle="-",
               linewidth=1.3, label="With suppression"),
        Line2D([0], [0], color="black", linestyle="--",
               linewidth=1.3, label="Without suppression")
    ]

    axB.legend(handles=handlesB, frameon=False, loc="upper right")
    axB.axhline(0, color="0.35", linewidth=1)

    axB.set_xlim(-50, 50)
    axB.set_xticks([-50, -25, 0, 25, 50])
    axB.set_xlabel("Preferred-position difference (deg)")
    axB.set_ylabel("Connection strength")

    if WEIGHT_YLIM is not None:
        axB.set_ylim(*WEIGHT_YLIM)

    axB.text(
        -0.15, 1.08, "B",
        transform=axB.transAxes,
        fontsize=16, fontweight="bold",
        va="top"
    )

    # ============================================================
    # C. MSE history
    # ============================================================
    axC = fig.add_subplot(outer[1, 0])

    df_sup = read_mse_history(folder_sup)
    df_no_sup = read_mse_history(folder_no_sup)

    for df, ls in zip([df_sup, df_no_sup], ["-", "--"]):
        axC.plot(
            df["epoch"], df["train_mse"],
            color="tab:blue", linestyle=ls,
            linewidth=1.3, marker="o", markersize=3
        )
        axC.plot(
            df["epoch"], df["validation_mse"],
            color="tab:red", linestyle=ls,
            linewidth=1.3, marker="o", markersize=3
        )

    handlesC = [
        Line2D([0], [0], color="black", linestyle="-",
               linewidth=1.3, marker="o", markersize=3,
               label="With suppression"),
        Line2D([0], [0], color="black", linestyle="--",
               linewidth=1.3, marker="o", markersize=3,
               label="Without suppression"),
        Line2D([0], [0], color="tab:blue", linestyle="-",
               linewidth=1.3, marker="o", markersize=3,
               label="Train"),
        Line2D([0], [0], color="tab:red", linestyle="-",
               linewidth=1.3, marker="o", markersize=3,
               label="Validation")
    ]

    axC.legend(
        handles=handlesC,
        frameon=False,
        loc="upper right",
        ncol=2,
        columnspacing=1.5,
        handlelength=2.5
    )

    axC.set_xlabel("Epoch")
    axC.set_ylabel("MSE")

    axC.text(
        -0.12, 1.08, "C",
        transform=axC.transAxes,
        fontsize=16, fontweight="bold",
        va="top"
    )

    # ============================================================
    # D. Suppression parameter history
    # ============================================================
    axD = fig.add_subplot(outer[1, 1])

    epoch, k = read_suppression_history(folder_sup)

    axD.plot(
        epoch, k,
        linewidth=1.3
    )

    axD.axhline(0, color="0.35", linewidth=1)

    axD.set_xlabel("Epoch")
    axD.set_ylabel("Suppression parameter k")

    axD.text(
        -0.15, 1.08, "D",
        transform=axD.transAxes,
        fontsize=16, fontweight="bold",
        va="top"
    )

    save_figure(fig, save)
    return fig


def suppression_analysis():
    checkpoint_sup = str(RESULTS_ROOT / "cpkt_suppression_pers/rnn-1880.pt")
    checkpoint_no_sup = str(RESULTS_ROOT / "cpkt_baseline_pers/rnn-1880.pt")

    folder_sup = str(RESULTS_ROOT / "cpkt_suppression_pers")
    folder_no_sup = str(RESULTS_ROOT / "cpkt_baseline_pers")

    dataset = make_dataset(input_pattern=1)
    vis_input, target, _, _ = get_trial(
        dataset, task=0, direction=1, position=8
    )

    # Two separately trained models for Panel B.
    model_sup = load_model(checkpoint_sup, use_att=False, use_sup=True)
    model_no_sup = load_model(checkpoint_no_sup, use_att=False, use_sup=False)

    # Panel A: same suppression-trained model, suppression ON versus OFF.
    out_sup_on, _ = run_model(model_sup, vis_input, use_sup=True)
    out_sup_off, _ = run_model(model_sup, vis_input, use_sup=False)

    plot_suppression_analysis(
        vis_input,
        target,
        out_sup_on,
        out_sup_off,
        model_sup,
        model_no_sup,
        folder_sup,
        folder_no_sup,
        save=str(FIGURES_ROOT / "suppression_analysis.png")
    )


if __name__ == "__main__":
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    suppression_analysis()
    plt.close("all")
