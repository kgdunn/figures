"""The same 24 values as a bar plot and as a dot plot, for the data-visualization chapter of the PID book.

The chapter's bar-plots page says that a bar must start at zero, because the
reader judges its length. A dot plot shows one mark per value, and the reader
judges its position, so the value axis can cover only the data. This figure
draws both for one measurement on 24 lots of plastic pellets, the DSC value of
https://openmv.net/info/raw-material-characterization (simulated data, made to
match an actual problem), sorted by value:

- left, horizontal bars from zero: the 24 bars differ little in length;
- right, dots on an axis from 17.4 to 19.8, with a light guide line from each
  lot's name to its dot: the differences between the lots fill the panel.

The guide lines run from the edge of the panel. Their length means nothing
once the axis leaves zero, so they are drawn light and thin.

The chapter shows the equivalent Plotly code; the committed figure is this
matplotlib rendering.

Usage
-----
    uv run --with pandas --with matplotlib python dot-plot.py [output_dir] [--data CSV]

Writes ``dot-plot-vs-bar-plot.png`` into ``output_dir`` (default: this script's
own directory). ``--data`` reads a local copy of
``raw-material-characterization.csv`` instead of downloading it.
"""

from __future__ import annotations

import argparse
import io
import pathlib

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

BLUE = "#0072B2"  # the bars of the chapter's other bar plots
INK = "#222222"
GRID = "#DDDDDD"
DPI = 200  # 1800 pixels wide: enough for the 700 pixels the book shows it at, on a dense screen
HERE = pathlib.Path(__file__).parent
URL = "https://openmv.net/file/raw-material-characterization.csv"
VALUE = "DSC"

mpl.rcParams.update(
    {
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
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
    }
)


def save(fig, outdir: pathlib.Path, name: str) -> None:
    """Write the figure as a PNG with a palette of 256 colours.

    These plots hold few colours, so the image looks the same, and its file is about 60% smaller
    for a reader on a slow connection.
    """
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=DPI)
    plt.close(fig)
    image = Image.open(buffer).convert("RGB").quantize(256, dither=Image.Dither.NONE)
    image.save(outdir / name, optimize=True)
    print(f"wrote {outdir / name}")


def figure(lots: pd.DataFrame, outdir: pathlib.Path) -> None:
    lots = lots.sort_values(VALUE)  # the largest value is drawn last, at the top
    names, values = lots["Lot number"], lots[VALUE]
    fig, (bars, dots) = plt.subplots(1, 2, figsize=(9, 6), sharey=True, layout="constrained")

    bars.barh(names, values, color=BLUE, height=0.7)
    bars.set_xlim(0, 20)
    bars.set_xticks([0, 5, 10, 15, 20])
    bars.set_title("Bars: the value axis starts at zero", loc="left")
    bars.grid(axis="x", color=GRID, linewidth=0.8)

    dots.hlines(names, 17.4, values, color=GRID, linewidth=0.8)
    dots.plot(values, names, "o", color=BLUE, markersize=7)
    dots.set_xlim(17.4, 19.8)
    dots.set_title("Dots: the value axis covers the data", loc="left")
    dots.grid(axis="x", color=GRID, linewidth=0.8)

    for ax in (bars, dots):
        ax.set_xlabel("DSC measurement")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.margins(y=0.02)
    bars.set_ylabel("Lot of plastic pellets")
    save(fig, outdir, "dot-plot-vs-bar-plot.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", nargs="?", type=pathlib.Path, default=HERE)
    parser.add_argument("--data", default=URL, help="a local copy of raw-material-characterization.csv")
    arguments = parser.parse_args()
    figure(pd.read_csv(arguments.data), arguments.output_dir)
