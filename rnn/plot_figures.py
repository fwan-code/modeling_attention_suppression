"""Derived from Unified_RNN_Figures.ipynb, manuscript figure cells; numerical model preserved from source notebook."""

import os
from pathlib import Path
RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", "results")).expanduser().resolve()
FIGURES_ROOT = Path(os.environ.get("FIGURES_ROOT", "figures")).expanduser().resolve()
import argparse
from .evaluation import *
from .evaluation import _activity_limits, _format_time_axis, _format_retino_axis

from matplotlib.lines import Line2D

def plot_figure1(
    vis_input, target, out_att_on, out_att_off,
    attention_model, baseline_model, save=None
):

    # =========================
    # Prepare activity maps
    # =========================

    maps = [
        to_map(vis_input[:, 0, :TOT_N]),
        to_map(target),
        to_map(out_att_on),
        to_map(out_att_off)
    ]

    titles = [
        "Input",
        "Desired output",
        "Attention ON",
        "Attention OFF"
    ]

    vmin, vmax = _activity_limits(maps, ACTIVITY_CLIM)

    # =========================
    # Figure layout
    # =========================

    fig = plt.figure(figsize=(16, 4.8))

    outer_gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.65, 1],
        left=0.065,
        right=0.96,
        bottom=0.15,
        top=0.88,
        wspace=0.22
    )

    # Right: connection profiles (panel B)
    axA = fig.add_subplot(outer_gs[0, 1])

    # Left: activity maps and colorbar (panel A)
    gsB = outer_gs[0, 0].subgridspec(
        1, 5,
        width_ratios=[1, 1, 1, 1, 0.065],
        wspace=0.22
    )

    # =========================
    # B. Connection profiles
    # =========================

    models = [
        attention_model,
        baseline_model
    ]

    labels = [
        "Trained with attention",
        "Trained without attention"
    ]

    linestyles = ["-", "--"]

    for model, label, ls in zip(
        models, labels, linestyles
    ):

        p = extract_connection_profiles(model)

        x = p["x"]

        meanS, semS = p["sym"]
        meanA, semA = p["cd_left"]

        # -------------------------
        # Symmetric connectivity
        # -------------------------

        axA.fill_between(
            x,
            meanS - semS,
            meanS + semS,
            color="tab:red",
            alpha=0.15,
            linewidth=0
        )

        axA.plot(
            x,
            meanS,
            linestyle=ls,
            color="tab:red",
            linewidth=1.8
        )

        # -------------------------
        # Asymmetric connectivity
        # -------------------------

        axA.fill_between(
            x,
            meanA - semA,
            meanA + semA,
            color="tab:blue",
            alpha=0.15,
            linewidth=0
        )

        axA.plot(
            x,
            meanA,
            linestyle=ls,
            color="tab:blue",
            linewidth=1.8
        )

    # Legend: training conditions
    condition_handles = [
        Line2D(
            [0], [0],
            color="black",
            linestyle=ls,
            linewidth=1.8,
            label=label
        )
        for label, ls in zip(labels, linestyles)
    ]

    axA.legend(
        handles=condition_handles,
        frameon=False,
        loc="upper right",
        fontsize=10
    )

    axA.axhline(
        0,
        color="0.35",
        linewidth=0.8
    )

    axA.set_xlim(-50, 50)
    axA.set_xticks([-50, -25, 0, 25, 50])

    axA.set_xlabel(
        "Preferred-position difference (deg)"
    )

    axA.set_ylabel("Connection strength")

    if WEIGHT_YLIM is not None:
        axA.set_ylim(*WEIGHT_YLIM)

    axA.set_aspect("auto")

    axA.text(
        -0.15, 1.08, "B",
        transform=axA.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top"
    )

    # =========================
    # A. Activity heatmaps
    # =========================

    axes_B = []

    for j in range(4):

        if j == 0:
            ax = fig.add_subplot(gsB[0, j])
        else:
            ax = fig.add_subplot(
                gsB[0, j],
                sharey=axes_B[0]
            )

        axes_B.append(ax)

    for j, (ax, data, title) in enumerate(
        zip(axes_B, maps, titles)
    ):

        im = ax.imshow(
            data,
            aspect="auto",
            cmap=CMAP,
            vmin=vmin,
            vmax=vmax,
            origin="upper",
            interpolation="nearest"
        )

        ax.set_title(title, fontsize=13, pad=8)

        # Consistent spatial and temporal limits
        ax.set_xlim(-0.5, TOT_N - 0.5)
        ax.set_ylim(data.shape[0] - 0.5, -0.5)

        # Retinotopic position
        ax.set_xticks([0, 50, 99])
        ax.set_xticklabels(["-50", "0", "49"])

        # Relative time and saccade boundaries
        _format_time_axis(ax, data.shape[0])

        if j == 0:
            ax.set_ylabel(
                "Time from saccade onset (ms)"
            )
        else:
            ax.tick_params(
                axis="y",
                labelleft=False
            )

    # =========================
    # Shared colorbar
    # =========================

    cax = fig.add_subplot(gsB[0, 4])

    cbar = fig.colorbar(
        im,
        cax=cax
    )

    cbar.ax.tick_params(labelsize=11)

    # =========================
    # Shared x-axis label
    # =========================

    pos_left = axes_B[0].get_position()
    pos_right = axes_B[-1].get_position()

    center_x = (pos_left.x0 + pos_right.x1) / 2

    fig.text(
        center_x,
        0.035,
        "Retinotopic position (deg)",
        ha="center",
        va="bottom",
        fontsize=13
    )

    # Panel A label
    axes_B[0].text(
        -0.42, 1.08, "A",
        transform=axes_B[0].transAxes,
        fontsize=18,
        fontweight="bold",
        va="top"
    )

    save_figure(fig, save)
    plt.show()

    return fig, axA, axes_B


def plot_figure2(
    out_sustained,
    out_fade,
    attention_fade_sigma=20,
    save=None
):

    # =========================
    # Prepare activity maps
    # =========================

    sustained = to_map(out_sustained)
    fade = to_map(out_fade)

    vmin, vmax = _activity_limits(
        [sustained, fade], ACTIVITY_CLIM
    )

    T = sustained.shape[0]
    time_rel = np.arange(T) - SACCADE_ONSET
    fade_time_rel = SACCADE_OFFSET - SACCADE_ONSET

    # =========================
    # Attention time courses
    # =========================

    att_sustained = np.ones(T)
    att_fade = np.ones(T)

    after_fade = time_rel > fade_time_rel

    att_fade[after_fade] = np.exp(
        -(time_rel[after_fade] - fade_time_rel)**2
        / (2 * attention_fade_sigma**2)
    )

    # =========================
    # Font sizes
    # =========================

    TITLE_SIZE = 10
    LABEL_SIZE = 10
    TICK_SIZE = 9
    PANEL_SIZE = 14
    ATT_LABEL_SIZE = 8
    ANNOTATION_SIZE = 7

    # =========================
    # Figure layout
    # =========================

    fig = plt.figure(
        figsize=(7.2, 4.8),
        constrained_layout=False
    )

    outer = fig.add_gridspec(
        1, 2,
        left=0.12,
        right=0.87,
        bottom=0.17,
        top=0.90,
        wspace=0.30
    )

    gsA = outer[0].subgridspec(
        1, 2,
        width_ratios=[4, 0.9],
        wspace=0.25
    )

    gsB = outer[1].subgridspec(
        1, 2,
        width_ratios=[4, 0.9],
        wspace=0.25
    )

    axA = fig.add_subplot(gsA[0, 0])
    axAttA = fig.add_subplot(gsA[0, 1], sharey=axA)

    axB = fig.add_subplot(gsB[0, 0], sharey=axA)
    axAttB = fig.add_subplot(gsB[0, 1], sharey=axA)

    extent = [
        -VISUAL_RANGE / 2,
        VISUAL_RANGE / 2,
        time_rel[-1] + 0.5,
        time_rel[0] - 0.5
    ]

    # =========================
    # Activity heatmaps
    # =========================

    for ax, data, title in zip(
        [axA, axB],
        [sustained, fade],
        ["Sustained attention", "Attention fades"]
    ):

        im = ax.imshow(
            data,
            aspect="auto",
            cmap=CMAP,
            vmin=vmin,
            vmax=vmax,
            origin="upper",
            extent=extent,
            interpolation="nearest"
        )

        ax.set_title(
            title,
            fontsize=TITLE_SIZE,
            pad=7
        )

        ax.set_xlabel(
            "Retinotopic position (deg)",
            fontsize=LABEL_SIZE,
            labelpad=5
        )

        ax.set_xticks([-50, 0, 50])

        ax.set_xlim(
            -VISUAL_RANGE / 2,
            VISUAL_RANGE / 2
        )

        ax.axhline(
            0,
            color="white",
            linestyle="--",
            linewidth=1.0
        )

        ax.axhline(
            fade_time_rel,
            color="white",
            linestyle="--",
            linewidth=1.0
        )

        ax.tick_params(
            axis="both",
            labelsize=TICK_SIZE,
            length=3,
            pad=3
        )

    # =========================
    # Time axis
    # =========================

    axA.set_ylabel(
        "Time from saccade onset (ms)",
        fontsize=LABEL_SIZE,
        labelpad=5
    )

    axA.set_yticks(
        np.arange(
            np.ceil(time_rel[0] / 50) * 50,
            time_rel[-1] + 1,
            50
        )
    )

    axB.tick_params(
        axis="y",
        left=False,
        labelleft=False
    )

    # =========================
    # Attention strength curves
    # =========================

    for ax, att in zip(
        [axAttA, axAttB],
        [att_sustained, att_fade]
    ):

        ax.plot(
            att,
            time_rel,
            color="tab:blue",
            linewidth=1.6
        )

        ax.axhline(
            0,
            color="0.5",
            linestyle="--",
            linewidth=0.8
        )

        ax.axhline(
            fade_time_rel,
            color="0.5",
            linestyle="--",
            linewidth=0.8
        )

        ax.set_xlim(-0.10, 1.10)
        ax.set_xticks([0, 1])

        ax.set_xlabel(
            "Attention\nstrength",
            fontsize=ATT_LABEL_SIZE,
            labelpad=5
        )

        ax.tick_params(
            axis="x",
            labelsize=TICK_SIZE,
            length=3,
            pad=3
        )

        ax.tick_params(
            axis="y",
            left=False,
            labelleft=False
        )

    # =========================
    # Fading attention annotation
    # =========================

    axB.annotate(
        "Attention begins\nto fade",
        xy=(30, fade_time_rel),
        xytext=(40, 20),
        arrowprops=dict(
            arrowstyle="->",
            color="white",
            linewidth=0.8
        ),
        color="white",
        fontsize=ANNOTATION_SIZE,
        ha="right",
        va="center"
    )

    # =========================
    # Align temporal dimensions
    # =========================

    for ax in [axA, axAttA, axB, axAttB]:

        ax.set_ylim(
            time_rel[-1] + 0.5,
            time_rel[0] - 0.5
        )

        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    # =========================
    # Panel labels
    # =========================

    axA.text(
        -0.38, 1.07, "A",
        transform=axA.transAxes,
        fontsize=PANEL_SIZE,
        fontweight="bold",
        va="top"
    )

    axB.text(
        -0.22, 1.07, "B",
        transform=axB.transAxes,
        fontsize=PANEL_SIZE,
        fontweight="bold",
        va="top"
    )

    # =========================
    # Shared activity colorbar
    # =========================

    cax = fig.add_axes([
        0.90,
        0.17,
        0.015,
        0.73
    ])

    cbar = fig.colorbar(im, cax=cax)

    cbar.set_label(
        "Activity",
        fontsize=LABEL_SIZE,
        labelpad=5
    )

    cbar.ax.tick_params(
        labelsize=TICK_SIZE,
        length=3,
        pad=3
    )

    cbar.outline.set_linewidth(0.8)

    # =========================
    # Save and display
    # =========================

    save_figure(fig, save)

    return fig


from matplotlib.lines import Line2D

def plot_figure4(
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

    df_sup = pd.read_csv(os.path.join(folder_sup, "mse_history.csv"))
    df_no_sup = pd.read_csv(os.path.join(folder_no_sup, "mse_history.csv"))

    for df, ls in zip([df_sup, df_no_sup], ["-", "--"]):
        axC.plot(
            df["epoch"], df["train_mse"],
            color="tab:blue", linestyle=ls,
            linewidth=1.3, marker="o", markersize=3
        )
        axC.plot(
            df["epoch"], df["test_mse"],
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
               label="Test")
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

    k = np.load(os.path.join(folder_sup, "k_history.npy"))
    epoch = np.load(os.path.join(folder_sup, "epoch_history.npy"))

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


from matplotlib.lines import Line2D

def plot_figure5(
    att_input, att_target, out_att_on, out_att_off,
    sup_input, sup_target, out_sup_on, out_sup_off,
    model_full, model_baseline,
    save=None
):

    # ============================================================
    # Font sizes
    # ============================================================

    TITLE_SIZE = 10
    LABEL_SIZE = 10
    TICK_SIZE = 9
    PANEL_SIZE = 16
    LEGEND_SIZE = 9
    SMALL_LABEL_SIZE = 9
    SMALL_TICK_SIZE = 8

    # ============================================================
    # Figure layout
    # ============================================================

    fig = plt.figure(
        figsize=(15, 7.5),
        constrained_layout=False
    )

    outer = fig.add_gridspec(
        1, 2,
        width_ratios=[1.65, 1],
        left=0.07,
        right=0.98,
        bottom=0.10,
        top=0.93,
        wspace=0.25
    )

    # Left side: Panel A, eight heatmaps
    gsA = outer[0, 0].subgridspec(
        2, 5,
        width_ratios=[1, 1, 1, 1, 0.065],
        height_ratios=[1, 1],
        wspace=0.24,
        hspace=0.30
    )

    # Right side: Panel B, connection profiles

    # ============================================================
    # A. Attention and suppression manipulations
    # ============================================================

    top_maps = [
        to_map(att_input[:, 0, :TOT_N]),
        to_map(att_target),
        to_map(out_att_on),
        to_map(out_att_off)
    ]

    bottom_maps = [
        to_map(sup_input[:, 0, :TOT_N]),
        to_map(sup_target),
        to_map(out_sup_on),
        to_map(out_sup_off)
    ]

    top_titles = [
        "Input",
        "Desired output",
        "Attention ON",
        "Attention OFF"
    ]

    bottom_titles = [
        "Input",
        "Desired output",
        "Suppression ON",
        "Suppression OFF"
    ]

    # Shared activity scale across all eight heatmaps

    all_maps = top_maps + bottom_maps

    vmin = 0
    vmax = max(np.nanmax(m) for m in all_maps)

    axesA = []

    for row, (maps, titles) in enumerate([
        (top_maps, top_titles),
        (bottom_maps, bottom_titles)
    ]):

        row_axes = []

        for j, (data, title) in enumerate(
            zip(maps, titles)
        ):

            ax = fig.add_subplot(gsA[row, j])
            row_axes.append(ax)

            im = ax.imshow(
                data,
                aspect="auto",
                cmap=CMAP,
                vmin=vmin,
                vmax=vmax,
                origin="upper",
                interpolation="nearest"
            )

            ax.set_title(
                title,
                fontsize=TITLE_SIZE,
                pad=7
            )

            # Retinotopic position

            ax.set_xlim(0, 100)

            ax.set_xticks([0, 50, 100])
            ax.set_xticklabels([-50, 0, 50])

            # Time relative to saccade onset

            _format_time_axis(ax, data.shape[0])

            ax.tick_params(
                axis="both",
                labelsize=TICK_SIZE,
                length=3,
                pad=3
            )

            if j != 0:
                ax.tick_params(
                    axis="y",
                    labelleft=False
                )

            # Only the bottom row shows spatial tick labels

            if row == 0:
                ax.tick_params(
                    axis="x",
                    labelbottom=False
                )

            row_axes[-1].set_xlabel("")
            row_axes[-1].set_ylabel("")

        axesA.append(row_axes)

    # Panel label A

    axesA[0][0].text(
        -0.38, 1.13, "A",
        transform=axesA[0][0].transAxes,
        fontsize=PANEL_SIZE,
        fontweight="bold",
        va="top"
    )

    # Shared colorbar

    cax = fig.add_subplot(gsA[:, 4])

    cbar = fig.colorbar(
        im,
        cax=cax
    )

    cbar.ax.tick_params(
        labelsize=TICK_SIZE,
        length=3,
        pad=3
    )

    # Shared axis labels

    left_A = axesA[0][0].get_position().x0
    right_A = axesA[0][-1].get_position().x1

    top_A = axesA[0][0].get_position().y1
    bottom_A = axesA[1][0].get_position().y0

    fig.text(
        (left_A + right_A) / 2,
        bottom_A - 0.055,
        "Retinotopic position (deg)",
        ha="center",
        va="center",
        fontsize=LABEL_SIZE
    )

    fig.text(
        left_A - 0.045,
        (top_A + bottom_A) / 2,
        "Time from saccade onset (ms)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=LABEL_SIZE
    )

    # ============================================================
    # B. Connection profiles with SEM
    # ============================================================

    axB = fig.add_subplot(outer[0, 1])
    axB.set_box_aspect(0.638)

    for model, ls in zip(
        [model_full, model_baseline],
        ["-", "--"]
    ):

        p = extract_connection_profiles(model)

        x = p["x"]

        # Retain both mean and SEM

        meanS, semS = p["sym"]
        meanA, semA = p["cd_left"]

        # Symmetric connectivity: SEM

        axB.fill_between(
            x,
            meanS - semS,
            meanS + semS,
            color="tab:red",
            alpha=0.18,
            linewidth=0
        )

        # Symmetric connectivity: mean

        axB.plot(
            x,
            meanS,
            color="tab:red",
            linestyle=ls,
            linewidth=1.5
        )

        # Asymmetric connectivity: SEM

        axB.fill_between(
            x,
            meanA - semA,
            meanA + semA,
            color="tab:blue",
            alpha=0.18,
            linewidth=0
        )

        # Asymmetric connectivity: mean

        axB.plot(
            x,
            meanA,
            color="tab:blue",
            linestyle=ls,
            linewidth=1.5
        )

    handlesB = [
        Line2D(
            [0], [0],
            color="black",
            linestyle="-",
            linewidth=1.5,
            label="Full"
        ),
        Line2D(
            [0], [0],
            color="black",
            linestyle="--",
            linewidth=1.5,
            label="Baseline"
        )
    ]

    axB.legend(
        handles=handlesB,
        frameon=False,
        loc="upper right",
        fontsize=LEGEND_SIZE
    )

    axB.axhline(
        0,
        color="0.35",
        linewidth=0.8
    )

    axB.set_xlim(-50, 50)
    axB.set_xticks([-50, -25, 0, 25, 50])

    axB.set_xlabel(
        "Preferred-position difference (deg)",
        fontsize=LABEL_SIZE
    )

    axB.set_ylabel(
        "Connection strength",
        fontsize=LABEL_SIZE
    )

    axB.tick_params(
        axis="both",
        labelsize=TICK_SIZE
    )

    if WEIGHT_YLIM is not None:
        axB.set_ylim(*WEIGHT_YLIM)

    axB.text(
        -0.15, 1.08, "B",
        transform=axB.transAxes,
        fontsize=PANEL_SIZE,
        fontweight="bold",
        va="top"
    )

    # ============================================================
    # Consistent spine widths
    # ============================================================

    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    # ============================================================
    # Save figure
    # ============================================================

    save_figure(fig, save)

    return fig


from matplotlib.lines import Line2D

def plot_figure6(folder_full, folder_baseline, save=None):
    SMALL_LABEL_SIZE = 11
    SMALL_TICK_SIZE = 10
    PANEL_SIZE = 16

    fig = plt.figure(figsize=(10, 4.2))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1, 1.2],
        left=0.10, right=0.98, bottom=0.18, top=0.88, wspace=0.40
    )

    # ============================================================
    # A. Suppression parameter history
    # ============================================================

    axA = fig.add_subplot(gs[0, 0])

    k = np.load(
        os.path.join(folder_full, "k_history.npy")
    )

    epoch = np.load(
        os.path.join(folder_full, "epoch_history.npy")
    )

    axA.plot(
        epoch,
        k,
        color="tab:blue",
        linewidth=1.2
    )

    axA.axhline(
        0,
        color="0.35",
        linewidth=0.8
    )

    axA.set_xlabel(
        "Epoch",
        fontsize=SMALL_LABEL_SIZE
    )

    axA.set_ylabel(
        "Suppression parameter $k$",
        fontsize=SMALL_LABEL_SIZE
    )

    axA.tick_params(
        axis="both",
        labelsize=SMALL_TICK_SIZE,
        length=3
    )

    axA.locator_params(
        axis="both",
        nbins=4
    )

    axA.text(
        -0.20, 1.12, "A",
        transform=axA.transAxes,
        fontsize=PANEL_SIZE,
        fontweight="bold",
        va="top"
    )

    # ============================================================
    # B. MSE history
    # ============================================================

    axB = fig.add_subplot(gs[0, 1])

    df_full = pd.read_csv(
        os.path.join(folder_full, "mse_history.csv")
    )

    df_baseline = pd.read_csv(
        os.path.join(folder_baseline, "mse_history.csv")
    )

    for df, ls in zip(
        [df_full, df_baseline],
        ["-", "--"]
    ):

        axB.plot(
            df["epoch"],
            df["train_mse"],
            color="tab:blue",
            linestyle=ls,
            linewidth=1.2,
            marker="o",
            markersize=2
        )

        axB.plot(
            df["epoch"],
            df["test_mse"],
            color="tab:red",
            linestyle=ls,
            linewidth=1.2,
            marker="o",
            markersize=2
        )

    handlesB = [
        Line2D([0], [0], color="tab:blue", linestyle="-",
            marker="o", markersize=2, label="Full train"),
        Line2D([0], [0], color="tab:red", linestyle="-",
            marker="o", markersize=2, label="Full validation"),
        Line2D([0], [0], color="tab:blue", linestyle="--",
            marker="o", markersize=2, label="Baseline train"),
        Line2D([0], [0], color="tab:red", linestyle="--",
            marker="o", markersize=2, label="Baseline validation")
    ]

    axB.legend(
        handles=handlesB,
        frameon=False,
        loc="upper right",
        fontsize=9,
        handlelength=2.5
    )

    axB.set_xlabel(
        "Epoch",
        fontsize=SMALL_LABEL_SIZE
    )

    axB.set_ylabel(
        "MSE",
        fontsize=SMALL_LABEL_SIZE
    )

    axB.tick_params(
        axis="both",
        labelsize=SMALL_TICK_SIZE,
        length=3
    )

    axB.locator_params(
        axis="both",
        nbins=4
    )

    axB.text(
        -0.20, 1.12, "B",
        transform=axB.transAxes,
        fontsize=PANEL_SIZE,
        fontweight="bold",
        va="top"
    )

    # ============================================================
    # Consistent spine widths
    # ============================================================

    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    # ============================================================
    # Save figure
    # ============================================================

    save_figure(fig, save)

    return fig

def figure_2():
    checkpoint_attention = str(RESULTS_ROOT / "cpkt_attention_trans/rnn-0880.pt")

    dataset = make_dataset(input_pattern=0)
    vis_input, target, _, _ = get_trial(dataset, task=0, direction=1, position=8)

    # Panel A
    model = load_model(
        checkpoint_attention,
        use_att=True,
        use_sup=False,
        W_att=0.8,
        sigma_att=15
    )

    out_att_on, _ = run_model(model, vis_input, use_att=True)
    out_att_off, _ = run_model(model, vis_input, use_att=False)

    # Panel B
    attention_trans = load_model(
        str(RESULTS_ROOT / "cpkt_attention_trans/rnn-0880.pt"),
        use_att=False,
        use_sup=False
    )

    baseline_trans = load_model(
        str(RESULTS_ROOT / "cpkt_baseline_trans/rnn-0880.pt"),
        use_att=False,
        use_sup=False
    )

    # Figure 1
    plot_figure1(
        vis_input,
        target,
        out_att_on,
        out_att_off,
        attention_trans,
        baseline_trans,
        save=str(FIGURES_ROOT / "figure2.png")
    )

def figure_3():
    checkpoint_attention = str(RESULTS_ROOT / "cpkt_attention_trans/rnn-0880.pt")

    memory_dataset = make_dataset(input_pattern=0)
    mem_input, mem_target, _, _ = get_trial(
        memory_dataset,
        task=0,
        direction=1,
        position=8
    )

    att_model = load_model(
        checkpoint_attention,
        use_att=True,
        use_sup=True,
        W_att=0.8,
        sigma_att=15
    )

    out_sustained, _ = run_model(
        att_model,
        mem_input,
        use_att=True
    )

    out_fade, _ = run_model(
        att_model,
        mem_input,
        use_att=True,
        attention_fade_time=SACCADE_OFFSET,
        attention_fade_sigma=20
    )

    plot_figure2(
        out_sustained,
        out_fade,
        attention_fade_sigma=20,
        save=str(FIGURES_ROOT / "figure3.png")
    )

def figure_4():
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

    plot_figure4(
        vis_input,
        target,
        out_sup_on,
        out_sup_off,
        model_sup,
        model_no_sup,
        folder_sup,
        folder_no_sup,
        save=str(FIGURES_ROOT / "figure4.png")
    );

def figure_5():
    checkpoint_full = str(RESULTS_ROOT / "cpkt_full/rnn-2880.pt")

    # ============================================================
    # Panel A top: Attention ON vs OFF
    # ============================================================

    dataset_att = make_dataset(input_pattern=0)

    att_input, att_target, _, _ = get_trial(
        dataset_att,
        task=0,
        direction=1,
        position=8
    )

    model_att = load_model(
        checkpoint_full,
        use_att=True,
        use_sup=False,
        W_att=0.8,
        sigma_att=15
    )

    out_att_on, _ = run_model(
        model_att,
        att_input,
        use_att=True
    )

    out_att_off, _ = run_model(
        model_att,
        att_input,
        use_att=False
    )


    # ============================================================
    # Panel A bottom: Suppression ON vs OFF
    # ============================================================

    dataset_sup = make_dataset(input_pattern=1)

    sup_input, sup_target, _, _ = get_trial(
        dataset_sup,
        task=0,
        direction=1,
        position=8
    )

    model_sup = load_model(
        checkpoint_full,
        use_att=True,
        use_sup=True,
        W_att=0.8,
        sigma_att=15
    )

    out_sup_on, _ = run_model(
        model_sup,
        sup_input,
        use_sup=True
    )

    out_sup_off, _ = run_model(
        model_sup,
        sup_input,
        use_sup=False
    )


    # ============================================================
    # Panel B
    # ============================================================

    model_full = load_model(
        checkpoint_full,
        use_att=False,
        use_sup=False
    )

    model_baseline = load_model(
        str(RESULTS_ROOT / "cpkt_baseline_mix/rnn-2880.pt"),
        use_att=False,
        use_sup=False
    )


    # ============================================================
    # Panels C and D
    # ============================================================

    folder_full = str(RESULTS_ROOT / "cpkt_full")
    folder_baseline = str(RESULTS_ROOT / "cpkt_baseline_mix")


    # ============================================================
    # Figure 5
    # ============================================================

    fig5 = plot_figure5(
        att_input, att_target, out_att_on, out_att_off,
        sup_input, sup_target, out_sup_on, out_sup_off,
        model_full, model_baseline,
        save=str(FIGURES_ROOT / "figure5.png")
    )
    plt.show()

def figure_6():
    fig6 = plot_figure6(
        folder_full, folder_baseline,
        save=str(FIGURES_ROOT / "figure6.png")
    )
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", choices=["2","3","4","5","6","all"], default="all")
    args = parser.parse_args()
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    functions = {"2": figure_2, "3": figure_3, "4": figure_4, "5": figure_5, "6": figure_6}
    for name in functions if args.figure == "all" else [args.figure]:
        functions[name]()
        plt.close("all")
