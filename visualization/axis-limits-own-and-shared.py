"""Two tags of one batch, drawn twice: each panel with its own limits, then both with the same limits.

For the "Axes and frames" tips of the data-visualization chapter of the PID book. The data
are the DuPont polymerization batches of Nomikos and MacGregor (1995),
https://openmv.net/info/polymerization, supplied scaled; batch 54 is the batch that the
chapter follows.

- Top row: the limits of each panel fit its own trajectory, so both trajectories fill the
  height of their panels.
- Bottom row: both panels have the limits of the two tags together, so the reader sees that
  ``Press-1`` moves over most of the scale and ``Press-2`` over a small part of it.

The chapter shows the equivalent Plotly code; the committed figure is this matplotlib rendering.

Usage
-----
    uv run --with pandas --with matplotlib --with pillow python axis-limits-own-and-shared.py [output_dir] [--data CSV]

Writes ``axis-limits-own-and-shared.png`` into ``output_dir`` (default: this script's own
directory). ``--data`` reads a local copy of ``polymerization.csv`` instead of downloading it.
"""

from __future__ import annotations

import argparse
import io
import pathlib

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator
from PIL import Image

VERMILLION = "#D55E00"  # batch 54, as in the chapter's other figures of this batch
INK = "#222222"
GRID = "#E3E3E3"
DPI = 200
HERE = pathlib.Path(__file__).parent
URL = "https://openmv.net/file/polymerization.csv"
BATCH = 54
TAGS = ["Press-1", "Press-2"]
ROWS = ["Each panel with its own limits", "Both panels with the same limits"]

mpl.rcParams.update(
    {
        # The book shows this figure about 650 pixels (6.5 inches) wide, so the text is sized for that.
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.edgecolor": "0.4",
        "xtick.color": "0.4",
        "ytick.color": "0.4",
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
    }
)


def save(fig, outdir: pathlib.Path, name: str) -> None:
    """Write the figure as a PNG with a palette of 256 colours: the same image in a smaller file."""
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=DPI)
    plt.close(fig)
    image = Image.open(buffer).convert("RGB").quantize(256, dither=Image.Dither.NONE)
    image.save(outdir / name, optimize=True)
    print(f"wrote {outdir / name}")


def main(outdir: pathlib.Path, data: str) -> None:
    table = pd.read_csv(data)
    batch = table[table["batch_id"] == BATCH].set_index("time")[TAGS]
    spans = batch.max() - batch.min()
    print(", ".join(f"{tag} covers {spans[tag]:.2f}" for tag in TAGS))
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, layout="constrained")
    axes[1, 1].sharey(axes[1, 0])  # only the bottom row shares its limits
    for row, heading in zip(axes, ROWS, strict=True):
        row[0].set_title(heading, loc="left", fontweight="bold")
        for ax, tag in zip(row, TAGS, strict=True):
            ax.grid(color=GRID, linewidth=0.6)
            ax.plot(batch.index, batch[tag], color=VERMILLION, linewidth=2.0)
            ax.set_ylabel(f"{tag} [scaled]")
            ax.set_xlim(1, 100)
            ax.set_xticks([1, 25, 50, 75, 100])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for ax in axes[1]:
        ax.set_xlabel("Sample")
    fig.align_ylabels()
    save(fig, outdir, "axis-limits-own-and-shared.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", nargs="?", type=pathlib.Path, default=HERE)
    parser.add_argument("--data", default=URL, help="a local copy of polymerization.csv")
    arguments = parser.parse_args()
    main(arguments.output_dir, arguments.data)
