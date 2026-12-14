"""Derived from misloc_trans.ipynb, cell 9; numerical model preserved from source notebook."""

import argparse
from PIL import Image, ImageChops
import matplotlib.pyplot as plt

# ============================================================
# Upload the three panels one at a time (keeps the order fixed)
# ============================================================

# ============================================================
# Helpers
# ============================================================
def trim(img, pad=10, thresh=10):
    """Crop the white border around an image, keeping `pad` pixels."""
    img = img.convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    mask = ImageChops.difference(img, bg).convert("L").point(
        lambda p: 255 if p > thresh else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return img
    l, t, r, b = bbox
    return img.crop((max(l - pad, 0), max(t - pad, 0),
                     min(r + pad, img.width), min(b + pad, img.height)))


def plot_panels(imgs, labels=("A", "B", "C"), panel_height=4.0,
                gap=0.3, label_space=0.35, save=None):
    """Place images side by side at equal height, with panel labels.

    panel_height : height of each panel in inches
    gap          : horizontal space between panels in inches
    label_space  : space above the panels for the A/B/C labels, in inches
    """
    imgs = [trim(im) for im in imgs]
    ratios = [im.width / im.height for im in imgs]

    fig_w = panel_height * sum(ratios) + gap * (len(imgs) - 1)
    fig_h = panel_height + label_space
    fig = plt.figure(figsize=(fig_w, fig_h))

    x = 0.0
    for im, r, lab in zip(imgs, ratios, labels):
        w = panel_height * r
        ax = fig.add_axes([x / fig_w, 0, w / fig_w, panel_height / fig_h])
        ax.imshow(im)
        ax.axis("off")
        fig.text(x / fig_w, 1, lab, fontsize=16, fontweight="bold",
                 ha="left", va="top")
        x += w + gap

    if save is not None:
        fig.savefig(save, dpi=300, facecolor="white")
    return fig

# ============================================================
# Plot
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assemble three existing Figure 1 panels")
    parser.add_argument("panels", nargs=3)
    parser.add_argument("--output", default="figure_ABC.png")
    args = parser.parse_args()
    fig = plot_panels([Image.open(p).convert("RGB") for p in args.panels], save=args.output)
    plt.close(fig)
