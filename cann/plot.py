"""Derived from misloc_trans.ipynb, cells 3–8; numerical model preserved from source notebook."""

import os
from pathlib import Path
RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", "results")).expanduser().resolve()
FIGURES_ROOT = Path(os.environ.get("FIGURES_ROOT", "figures")).expanduser().resolve()
import numpy as np
import matplotlib.pyplot as plt
from .model import CANN1D

import easydict

# ============================================================
# Model parameters
# ============================================================

args = easydict.EasyDict({

    # --------------------------------------------------------
    # Spatial representation
    # --------------------------------------------------------

    "totX": 100,      # Total represented retinal visual space (deg)
                      # Network covers -50 to +49 degrees

    "Nx": 100,        # Number of spatially tuned neural units
                      # Spatial resolution = totX / Nx = 1 deg/unit


    # --------------------------------------------------------
    # Simulation timing
    # --------------------------------------------------------

    "totT": 345,      # Total simulation duration (ms)

    "dt": 1,          # Numerical integration time step (ms)

    "tau": 30,        # Neural time constant (ms)
                      # Controls how quickly network activity evolves


    # --------------------------------------------------------
    # Saccade timing
    # --------------------------------------------------------

    "sacOn": 160,     # Saccade onset time (ms)

    "sacDur": 50,     # Saccade duration (ms)
                      # Therefore saccade offset = 210 ms


    # --------------------------------------------------------
    # Symmetric recurrent connectivity
    # --------------------------------------------------------

    "excSigma": 7,    # Width of recurrent excitation (deg)

    "inhSigma": 7.8,  # Width of recurrent inhibition (deg)
                      # Broader than excitation, producing Mexican-hat connectivity

    "excAmp": 0.8,  # Strength of recurrent excitation

    "inhAmp": 0.684,    # Strength of recurrent inhibition


    # --------------------------------------------------------
    # External visual stimulus
    # --------------------------------------------------------

    "inputSigma": 5,  # Spatial width of Gaussian visual input (deg)

    "inputAmp": 0.5,    # Strength/amplitude of external visual input


    # --------------------------------------------------------
    # Initial stimulus and eye positions
    # --------------------------------------------------------

    "x0": 6,          # Initial retinal position of the stimulus (deg)
                      # Positive value = right of current fixation

    "e0": -6,         # Initial eye position relative to screen center (deg)


    # --------------------------------------------------------
    # Corollary discharge (CD)
    # --------------------------------------------------------

    "cdSigma": 60,    # Temporal width of the CD signal (ms)

    "cdAmp": 0.97,    # Maximum amplitude of the CD signal
                      # Controls strength of asymmetric connectivity

    "cdShift": 0,     # Temporal shift of the CD signal relative to
                      # its default center


    # --------------------------------------------------------
    # Sensory response delay
    # --------------------------------------------------------

    "respDelay": 0,   # Retinal-to-network response delay (ms)


    # --------------------------------------------------------
    # Saccadic suppression
    # --------------------------------------------------------

    "cdk": 0,         # Strength of CD-dependent saccadic suppression
                      # suppress(t) = 1 / (1 + cdk * |CD(t)|)
                      #
                      # cdk = 0 means NO saccadic suppression


    # --------------------------------------------------------
    # Gamma-shaped temporal sensory response
    # --------------------------------------------------------

    "gammaShape": 6,  # Shape parameter of gamma temporal response

    "gammaScale": 8,  # Scale parameter of gamma temporal response (ms)
                      #
                      # Gamma response peak occurs approximately at:
                      # (shape - 1) * scale = 40 ms


    # --------------------------------------------------------
    # Attention
    # --------------------------------------------------------

    "attSigma": 8,    # Spatial width of attentional modulation (deg)

    "attAmp": 0,      # Strength of attentional modulation
                      # 0 means attention is currently disabled


    # --------------------------------------------------------
    # Probe
    # --------------------------------------------------------

    "probeOn": 0      # Probe onset time (ms)
})

if __name__ == '__main__':
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    # Run original CANN
    cann_original = CANN1D(args)
    cann_original.x1 = cann_original.x0

    # Present stimulus from 0–50 ms
    cann_original.runCann(input_on=0, input_off=50)

    input_map = cann_original.input.copy()
    output_original = cann_original.snapshots.copy()


    # ============================================================
    # Run scaled Mexican-hat model
    # ============================================================

    scale_factor = 0.7

    cann_scaled = CANN1D(args)
    cann_scaled.x1 = cann_scaled.x0

    # Weaken symmetric recurrent connectivity
    cann_scaled.Jsym = scale_factor * cann_scaled.Jsym

    cann_scaled.runCann(input_on=0, input_off=50)

    output_scaled = cann_scaled.snapshots.copy()


    # ============================================================
    # Match spatial range used for the trained RNN
    # ============================================================

    pos_mask = (cann_original.xs >= -50) & (cann_original.xs <= 50)

    input_show = input_map[:, pos_mask]
    output_original_show = output_original[:, pos_mask]
    output_scaled_show = output_scaled[:, pos_mask]


    # ============================================================
    # Use same color scale for both CANN outputs
    # ============================================================

    output_vmax = max(output_original_show.max(), output_scaled_show.max())



    import numpy as np

    def measure_updating_amplitude(cann, pre_time=-50, post_time=100):
        """
        Measure CD-driven spatial updating from the activity bump.

        pre_time and post_time are relative to saccade onset (ms).
        """

        # Convert relative times to simulation indices
        pre_idx = int(round((cann.sacOn + pre_time) / cann.dt))
        post_idx = int(round((cann.sacOn + post_time) / cann.dt))

        if not (0 <= pre_idx < cann.Nt and 0 <= post_idx < cann.Nt):
            raise ValueError("Requested times are outside the simulation.")

        # Population activity
        pre_activity = cann.snapshots[pre_idx]
        post_activity = cann.snapshots[post_idx]

        # Center of mass
        def decode_position(activity):
            total = np.sum(activity)
            if total <= 0:
                return np.nan
            return np.sum(cann.xs * activity) / total

        pre_position = decode_position(pre_activity)
        post_position = decode_position(post_activity)

        # Effective displacement of represented position
        displacement = post_position - pre_position
        amplitude = abs(displacement)

        print(f"Pre-saccadic position:  {pre_position:.3f}°")
        print(f"Post-saccadic position: {post_position:.3f}°")
        print(f"Signed displacement:   {displacement:.3f}°")
        print(f"Updating amplitude:    {amplitude:.3f}°")

        return displacement, amplitude


    # Original CANN
    print("Original CANN")
    displacement_original, amplitude_original = measure_updating_amplitude(
        cann_original,
        pre_time=-50,
        post_time=100
    )

    print()

    # Scaled CANN
    print("Scaled CANN")
    displacement_scaled, amplitude_scaled = measure_updating_amplitude(
        cann_scaled,
        pre_time=-50,
        post_time=100
    )


    # ============================================================
    # Plot
    # Time shown relative to saccade onset
    # ============================================================

    # Shared maximum across input and both outputs
    activity_vmax = max(
        np.max(input_show),
        np.max(output_original_show),
        np.max(output_scaled_show)
    )

    fig, axs = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(20, 10)
    )


    # -----------------------------
    # Input
    # -----------------------------

    im = axs[0].imshow(
        input_show,
        aspect="auto",
        origin="upper",
        vmin=0,
        vmax=activity_vmax
    )

    axs[0].set_title(
        "Input",
        fontsize=25
    )


    # -----------------------------
    # With attention
    # -----------------------------

    axs[1].imshow(
        output_original_show,
        aspect="auto",
        origin="upper",
        vmin=0,
        vmax=activity_vmax
    )

    axs[1].set_title(
        "With Attention",
        fontsize=25
    )


    # -----------------------------
    # Without attention
    # -----------------------------

    axs[2].imshow(
        output_scaled_show,
        aspect="auto",
        origin="upper",
        vmin=0,
        vmax=activity_vmax
    )

    axs[2].set_title(
        "Without Attention",
        fontsize=25
    )


    # ============================================================
    # Axis formatting
    # ============================================================

    relative_time_ticks = np.array([
        -150,
        -100,
        -50,
        0,
        50,
        100,
        150
    ])

    absolute_tick_positions = (
        relative_time_ticks
        + cann_original.sacOn
    )

    valid = (
        (absolute_tick_positions >= 0)
        & (absolute_tick_positions < cann_original.Nt)
    )

    relative_time_ticks = relative_time_ticks[valid]
    absolute_tick_positions = absolute_tick_positions[valid]


    for ax in axs:

        ax.tick_params(
            axis="both",
            labelsize=20
        )

        ax.set_yticks(
            absolute_tick_positions
        )

        ax.set_yticklabels(
            relative_time_ticks,
            fontsize=20
        )

        # Saccade onset
        ax.axhline(
            y=cann_original.sacOn,
            color="white",
            linestyle="--",
            linewidth=2
        )

        # Saccade offset
        ax.axhline(
            y=cann_original.sacOff,
            color="white",
            linestyle="--",
            linewidth=2
        )


    # Only left panel needs y-axis label
    axs[0].set_ylabel(
        "Time",
        fontsize=25
    )


    # ============================================================
    # Shared color scale
    # ============================================================

    cbar = fig.colorbar(
        im,
        ax=axs,
        fraction=0.025,
        pad=0.02
    )

    cbar.ax.tick_params(
        labelsize=20
    )

    cbar.set_label(
        "Activity",
        fontsize=25
    )


    fig.savefig(FIGURES_ROOT / "cann_activity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ============================================================
    # Plot Jsym and Jasym on the same figure
    # Original vs scaled Mexican-hat model
    # ============================================================

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D



    # ------------------------------------------------------------
    # Take connectivity profile from center neuron
    # ------------------------------------------------------------

    mid_idx = cann_original.Nx // 2

    x_conn = (
        cann_original.xs
        - cann_original.xs[mid_idx]
    )


    # ------------------------------------------------------------
    # Connectivity profiles
    # ------------------------------------------------------------

    # Original model
    Jsym_original = cann_original.Jsym[mid_idx, :]
    Jasy_original = cann_original.Jasy[mid_idx, :]

    # Scaled model
    Jsym_scaled = cann_scaled.Jsym[mid_idx, :]
    Jasy_scaled = cann_scaled.Jasy[mid_idx, :]


    # ============================================================
    # Plot
    # ============================================================

    fig = plt.figure(
        figsize=(10, 6),
        dpi=50
    )

    ax = fig.add_subplot(111)

    plt.plot(
        x_conn,
        Jsym_original,
        color='r',
        linewidth=3
    )

    plt.plot(
        x_conn,
        Jasy_original,
        color='b',
        linewidth=3
    )

    plt.plot(
        x_conn,
        Jsym_scaled,
        color='r',
        linewidth=3,
        linestyle='--'
    )

    plt.plot(
        x_conn,
        Jasy_scaled,
        color='b',
        linewidth=3,
        linestyle='--'
    )

    # Legend showing condition by linestyle only
    legend_lines = [
        Line2D([0], [0], color='black', linewidth=3, linestyle='-',
               label='Original'),
        Line2D([0], [0], color='black', linewidth=3, linestyle='--',
               label='Scaled')
    ]

    plt.legend(handles=legend_lines, fontsize=20)


    # ============================================================
    # Formatting
    # ============================================================

    plt.xlabel(
        'Preferred-position difference (deg)',
        fontsize=20
    )

    plt.ylabel(
        'Connection',
        fontsize=20
    )

    plt.xticks(
        [-50, -25, 0, 25, 50],
        ['-50', '-25', '0', '25', '50'],
        fontsize=30
    )

    plt.yticks(
        fontsize=25
    )

    plt.xlim(
        -50,
        50
    )

    plt.axhline(
        0,
        color='k',
        linewidth=1
    )

    plt.tight_layout()

    fig.savefig(FIGURES_ROOT / "cann_connectivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


    def plot_cann_figure(
        cann_original,
        cann_scaled,
        input_show,
        output_original_show,
        output_scaled_show,
        save=None
    ):
        # ============================================================
        # Global figure style
        # ============================================================
        cmap = "viridis"
        linewidth = 1.3

        fig = plt.figure(figsize=(13, 4.5), constrained_layout=True)

        outer = fig.add_gridspec(
            1, 2,
            width_ratios=[1, 1.5],
            wspace=0.18
        )

        # ============================================================
        # A. Connection profiles
        # ============================================================
        axA = fig.add_subplot(outer[0, 0])

        mid_idx = cann_original.Nx // 2
        x_conn = cann_original.xs - cann_original.xs[mid_idx]

        Jsym_original = cann_original.Jsym[mid_idx, :]
        Jasy_original = cann_original.Jasy[mid_idx, :]

        Jsym_scaled = cann_scaled.Jsym[mid_idx, :]
        Jasy_scaled = cann_scaled.Jasy[mid_idx, :]

        axA.plot(x_conn, Jsym_original, color="tab:red", linewidth=linewidth, linestyle="-")
        axA.plot(x_conn, Jsym_scaled, color="tab:red", linewidth=linewidth, linestyle="--")

        axA.plot(x_conn, Jasy_original, color="tab:blue", linewidth=linewidth, linestyle="-")
        axA.plot(x_conn, Jasy_scaled, color="tab:blue", linewidth=linewidth, linestyle="--")

        handlesA = [
            Line2D([0], [0], color="black", linewidth=linewidth, linestyle="-", label="Original"),
            Line2D([0], [0], color="black", linewidth=linewidth, linestyle="--", label="Scaled down")
        ]

        axA.legend(handles=handlesA, frameon=False, loc="upper right")
        axA.axhline(0, color="0.35", linewidth=1)

        axA.set_xlim(-50, 50)
        axA.set_xticks([-50, -25, 0, 25, 50])
        axA.set_xlabel("Preferred-position difference (deg)")
        axA.set_ylabel("Connection strength")

        axA.text(-0.15, 1.08, "A", transform=axA.transAxes,
                 fontsize=16, fontweight="bold", va="top")

        # ============================================================
        # B. Activity maps
        # ============================================================
        gsB = outer[0, 1].subgridspec(1, 3, wspace=0.06)

        maps = [input_show, output_original_show, output_scaled_show]
        titles = ["Input", "Original", "Scaled down"]

        vmin = 0
        vmax = max(np.nanmax(m) for m in maps)

        relative_time_ticks = np.array([-150, -100, -50, 0, 50, 100, 150])
        absolute_tick_positions = relative_time_ticks + cann_original.sacOn

        valid = (
            (absolute_tick_positions >= 0)
            & (absolute_tick_positions < cann_original.Nt)
        )

        relative_time_ticks = relative_time_ticks[valid]
        absolute_tick_positions = absolute_tick_positions[valid]

        axesB = []

        for j, (data, title) in enumerate(zip(maps, titles)):
            ax = fig.add_subplot(gsB[0, j])
            axesB.append(ax)

            im = ax.imshow(
                data,
                aspect="auto",
                origin="upper",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax
            )

            ax.set_title(title)
            ax.set_yticks(absolute_tick_positions)

            if j == 0:
                ax.set_yticklabels(relative_time_ticks)
            else:
                ax.set_yticklabels([])

            n_pos = data.shape[1]
            ax.set_xlim(0, n_pos)
            ax.set_xticks([0, n_pos / 2, n_pos])
            ax.set_xticklabels([-50, 0, 50])

            ax.axhline(cann_original.sacOn, color="white", linestyle="--", linewidth=linewidth)
            ax.axhline(cann_original.sacOff, color="white", linestyle="--", linewidth=linewidth)

        axesB[0].text(-0.28, 1.08, "B", transform=axesB[0].transAxes,
                      fontsize=16, fontweight="bold", va="top")


        # ============================================================
        # Shared labels and colorbar for Panel B
        # ============================================================
        fig.canvas.draw()

        left_B = axesB[0].get_position().x0
        right_B = axesB[-1].get_position().x1
        bottom_B = axesB[0].get_position().y0
        top_B = axesB[0].get_position().y1

        fig.text(
            (left_B + right_B) / 2,
            bottom_B - 0.045,
            "Retinotopic position (deg)",
            ha="center",
            va="top"
        )

        fig.text(
            left_B - 0.045,
            (bottom_B + top_B) / 2,
            "Time from saccade onset (ms)",
            ha="center",
            va="center",
            rotation=90
        )

        cax = fig.add_axes([
            right_B + 0.008,
            bottom_B,
            0.008,
            top_B - bottom_B
        ])

        fig.colorbar(im, cax=cax)

        # ============================================================
        # Save
        # ============================================================
        if save is not None:
            fig.savefig(save, dpi=300, bbox_inches="tight")

        return fig


    # ============================================================
    # Generate the updated figure
    # ============================================================
    fig = plot_cann_figure(
        cann_original,
        cann_scaled,
        input_show,
        output_original_show,
        output_scaled_show,
        save=None
    )

    fig.savefig(FIGURES_ROOT / "cann_composite.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
