"""Manuscript Figure 1: circuit model of transsaccadic spatial updating.

    A: circuit schematic (static image, cann/assets/figure1A_schematic.png)
    B: connection profiles of the center unit for the ORIGINAL weights only.
       This is Figure 2A (cann/plot_attention.py) with the reduced curves
       removed, so the original-weight curves have the same values, colors
       and line width in both figures (drawn solid here).
    C: CD time course, Gaussian centered at the saccade midpoint.

Run from the repository root:
    MPLBACKEND=Agg python -m cann.plot_figure1
Writes FIGURES_ROOT/figure1.png (default figures/).
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .plot_attention import run_cann

FIGURES_ROOT = Path(os.environ.get("FIGURES_ROOT", "figures")).expanduser().resolve()
SCHEMATIC = Path(__file__).resolve().parent / "assets" / "figure1A_schematic.png"

# Panels B and C use the plot-area shape of Figure 2A (4.66 x 3.66 in)
BOX_ASPECT = 3.66 / 4.66

# Same line width as Figure 2A; solid lines (only one set of weights shown)
LINEWIDTH = 1.3
ORIGINAL_STYLE = "-"

# Font sizes chosen so that, at the manuscript's print width (full text
# width), text matches the printed size of the other figures (~6-7 pt).
LABEL_SIZE = 19
TICK_SIZE = 17
LEGEND_SIZE = 17
PANEL_SIZE = 27


def plot_figure1(cann, save=None):
    fig = plt.figure(figsize=(17.5, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.08)

    # A. Schematic
    axA = fig.add_subplot(gs[0, 0])
    axA.imshow(plt.imread(SCHEMATIC), interpolation="lanczos")
    axA.set_axis_off()

    # B. Connection profiles, original weights only (as in Figure 2A)
    axB = fig.add_subplot(gs[0, 1])
    mid_idx = cann.Nx // 2
    x_conn = cann.xs - cann.xs[mid_idx]
    axB.plot(x_conn, cann.Jsym[mid_idx], color="tab:red",
             linewidth=LINEWIDTH, linestyle=ORIGINAL_STYLE)
    axB.plot(x_conn, cann.Jasy[mid_idx], color="tab:blue",
             linewidth=LINEWIDTH, linestyle=ORIGINAL_STYLE)
    axB.axhline(0, color="0.35", linewidth=1)
    handles = [
        Line2D([0], [0], color="tab:red", linewidth=LINEWIDTH,
               linestyle=ORIGINAL_STYLE, label="Symmetric"),
        Line2D([0], [0], color="tab:blue", linewidth=LINEWIDTH,
               linestyle=ORIGINAL_STYLE, label="CD-gated"),
    ]
    axB.legend(handles=handles, frameon=False, loc="upper left", fontsize=LEGEND_SIZE)
    axB.set_xlim(-50, 50)
    axB.set_xticks([-50, -25, 0, 25, 50])
    axB.set_yticks([-0.05, 0, 0.05, 0.10])  # same ticks as Figure 2A
    axB.set_xlabel("Preferred-position difference (deg)", fontsize=LABEL_SIZE)
    axB.set_ylabel("Connection strength", fontsize=LABEL_SIZE)
    axB.tick_params(labelsize=TICK_SIZE)
    axB.set_box_aspect(BOX_ASPECT)

    # C. CD time course
    axC = fig.add_subplot(gs[0, 2])
    t_rel = np.arange(cann.Nt) * cann.dt - cann.sacOn
    axC.plot(t_rel, cann.cd, color="tab:blue", linewidth=LINEWIDTH)
    for t in (0, cann.sacOff - cann.sacOn):
        axC.axvline(t, color="0.4", linestyle="--", linewidth=0.8)
    axC.set_xlim(t_rel[0], t_rel[-1])
    axC.set_ylim(0, 1.0)
    axC.set_xticks([-150, -100, -50, 0, 50, 100, 150])
    axC.set_xlabel("Time from saccade onset (ms)", fontsize=LABEL_SIZE)
    axC.set_ylabel("CD activity", fontsize=LABEL_SIZE)
    axC.tick_params(labelsize=TICK_SIZE)
    axC.set_box_aspect(BOX_ASPECT)

    # Panel letters, level with the top of panels B and C
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    top = max(ax.get_tightbbox(renderer).transformed(to_fig).y1 for ax in (axB, axC))
    xA = axA.get_position().x0
    xB = axB.yaxis.label.get_window_extent(renderer).transformed(to_fig).x0
    xC = axC.yaxis.label.get_window_extent(renderer).transformed(to_fig).x0
    for letter, x in (("A", xA), ("B", xB), ("C", xC)):
        fig.text(x, top, letter, ha="right" if letter != "A" else "left", va="top",
                 fontsize=PANEL_SIZE, fontweight="bold")

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    fig = plot_figure1(run_cann(), save=FIGURES_ROOT / "figure1.png")
    plt.close(fig)
