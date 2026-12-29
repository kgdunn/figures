"""Three trajectories, improved in three steps, for the data-visualization chapter of the PID book.

The chapter's time-series page starts from a plot of three variables, "Type A",
"Type B" and "Type C", drawn with the default settings of a spreadsheet package
in 2009 (``three_correlated_variables_-_badly_displayed_in_Numbers.png``, which
stays as it is), and improves it in three steps. These are the three steps, on
the same 43 samples, one every 12 hours:

- ``three-trajectories-one-axis.png``: one pair of axes, with a marker shape
  for each variable, its name at the end of its line in place of a legend, and
  the dates as day and month.
- ``three-trajectories-panels.png``: one panel for each variable on a shared
  time axis, each with its own vertical scale.
- ``three-trajectories-sparklines.png``: three sparklines. Each has its first
  and its last value printed at its ends, and its lowest and its highest value
  marked and printed at their points.

The values are in ``three_correlated_variables.csv``, exported from the cells of
``three_correlated_variables.numbers``. The chapter's code carries them to two
decimals, so this script rounds them in the same way. The chapter shows the
equivalent Plotly code; the committed figures are these matplotlib renderings.

Usage
-----
    uv run --with pandas --with matplotlib python three-trajectories.py [output_dir]

Writes the three PNGs into ``output_dir`` (default: this script's own directory).
"""

from __future__ import annotations

import io
import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

# One colour and one marker shape for each variable. The three colours clear the data-viz palette
# validator for every pair, also under a simulated colour-vision deficiency (worst pair 11.0 Delta E).
STYLE = {"Type A": ("#0072B2", "o"), "Type B": ("#009E73", "s"), "Type C": ("#D55E00", "D")}
VERMILLION = "#D55E00"  # the marked points of the sparklines
INK = "#222222"
GRID = "#DDDDDD"
DPI = 200
HERE = pathlib.Path(__file__).parent

mpl.rcParams.update(
    {
        "font.size": 11,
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
        "text.color": INK,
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


def dates(ax) -> None:
    """A tick every three days, written as day and month."""
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))


def one_axis(three: pd.DataFrame, outdir: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for name, (colour, marker) in STYLE.items():
        ax.plot(three.index, three[name], color=colour, marker=marker, markersize=5, linewidth=1.5)
        # The name at the end of the line, in place of a legend.
        ax.annotate(name, (three.index[-1], three[name].iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center")
    dates(ax)
    ax.margins(x=0.01)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("2009")
    save(fig, outdir, "three-trajectories-one-axis.png")


def panels(three: pd.DataFrame, outdir: pathlib.Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 4.4), sharex=True, layout="constrained")
    for ax, name in zip(axes, three.columns):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.plot(three.index, three[name], color=INK, marker="o", markersize=3.5, linewidth=1.3)
        ax.set_ylabel(name)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.01)
    dates(axes[-1])
    axes[-1].set_xlabel("2009")
    fig.align_ylabels(axes)
    save(fig, outdir, "three-trajectories-panels.png")


def sparklines(three: pd.DataFrame, outdir: pathlib.Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(4.6, 2.5))
    fig.subplots_adjust(left=0.30, right=0.89, top=0.90, bottom=0.10, hspace=1.1)
    text = {"textcoords": "offset points", "fontsize": 9.5, "annotation_clip": False}
    for ax, name in zip(axes, three.columns):
        series = three[name]
        ends = series.iloc[[0, -1]]
        ax.plot(series.index, series, color=INK, linewidth=1.1)
        ax.plot(ends.index, ends, "o", color=INK, markersize=3.5, clip_on=False)
        # The name, then the first and the last value beside their points.
        ax.annotate(name, (-0.46, 0.5), xycoords="axes fraction", ha="left", va="center", fontsize=9.5)
        for when, offset, side in ((series.index[0], -6, "right"), (series.index[-1], 6, "left")):
            ax.annotate(f"{series[when]:.2f}", (when, series[when]), xytext=(offset, 0), ha=side, va="center", **text)
        # The lowest value is printed below its point and the highest value above its point.
        for when, offset, side in ((series.idxmin(), -5, "top"), (series.idxmax(), 5, "bottom")):
            ax.plot(when, series[when], "o", color=VERMILLION, markersize=3.5, clip_on=False)
            ax.annotate(f"{series[when]:.2f}", (when, series[when]), xytext=(0, offset), ha="center", va=side, **text)
        ax.axis("off")
    save(fig, outdir, "three-trajectories-sparklines.png")


if __name__ == "__main__":
    outdir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    three = pd.read_csv(HERE / "three_correlated_variables.csv", index_col="Time", parse_dates=True).round(2)
    one_axis(three, outdir)
    panels(three, outdir)
    sparklines(three, outdir)
