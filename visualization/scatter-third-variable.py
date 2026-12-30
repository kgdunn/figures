"""A scatter plot before and after a third variable is shown, for an exercise of the PID book.

The bioreactor yields data, https://openmv.net/info/bioreactor-yields, hold 14 runs: the
temperature, the duration, the impeller speed, whether the reactor had baffles, and the yield.

- Left: the yield against the temperature, every run with the same marker.
- Right: the same runs, with the colour and the shape of the marker showing the baffles. The runs
  with baffles lie below the others and were made at the higher temperatures. A band marks the
  temperatures at which both kinds of run were made.

The chapter shows the equivalent Plotly code; the committed figure is this matplotlib rendering.

Usage
-----
    uv run --with pandas --with matplotlib --with pillow python scatter-third-variable.py [output_dir] [--data CSV]

Writes ``scatter-third-variable.png`` into ``output_dir`` (default: this script's own directory).
``--data`` reads a local copy of ``bioreactor-yields.csv`` instead of downloading it.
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

BLUE, VERMILLION = "#0072B2", "#D55E00"
STYLE = {"No": (BLUE, "o", "no baffles"), "Yes": (VERMILLION, "s", "with baffles")}
OVERLAP = (78, 92)  # both kinds of run were made between these temperatures
INK = "#222222"
GRID = "#E3E3E3"
DPI = 200
HERE = pathlib.Path(__file__).parent
URL = "https://openmv.net/file/bioreactor-yields.csv"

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
    runs = pd.read_csv(data)
    both = runs[runs["temperature"].between(*OVERLAP)]
    for baffles, group in both.groupby("baffles"):
        print(f"baffles {baffles}: {len(group)} runs, mean yield {group['yield'].mean():.1f}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.9), sharex=True, sharey=True, layout="constrained")
    left.scatter(runs["temperature"], runs["yield"], s=46, color="0.35", edgecolor="white", linewidth=0.8, zorder=3)
    left.set_title("Every run with the same marker")

    right.axvspan(*OVERLAP, color="0.93", linewidth=0, zorder=1)
    right.text(sum(OVERLAP) / 2, 64.5, "both kinds of run", ha="center", va="top", fontsize=9, color="0.35")
    for baffles, (colour, marker, label) in STYLE.items():
        group = runs[runs["baffles"] == baffles]
        right.scatter(group["temperature"], group["yield"], s=46, color=colour, marker=marker,
                      edgecolor="white", linewidth=0.8, zorder=3, label=label)
    # In a frame, so that its two markers are not read as runs; in the corner that holds no run.
    right.legend(loc="lower left", frameon=True, edgecolor="0.8", labelcolor=INK, fontsize=10)
    right.set_title("The marker shows the baffles")

    for ax in (left, right):
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_xlabel("Temperature [°C]")
        ax.set_xlim(56, 104)
        ax.set_ylim(25, 65)
    left.set_ylabel("Yield [%]")
    save(fig, outdir, "scatter-third-variable.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", nargs="?", type=pathlib.Path, default=HERE)
    parser.add_argument("--data", default=URL, help="a local copy of bioreactor-yields.csv")
    arguments = parser.parse_args()
    main(arguments.output_dir, arguments.data)
