"""Three views of one batch's trajectories, for the data-visualization chapter of the PID book.

The chapter opens by asking how to visualize the readings of 25 sensors over one
batch. These figures answer it on the DuPont polymerization data of Nomikos and
MacGregor (1995), https://openmv.net/info/polymerization: 55 batches, ten tags,
100 samples per batch, supplied scaled. Batch 54 is drawn three times:

- ``batch-trajectories-one-axis.png``: its ten tags on one pair of axes, which
  is what a first plot of the table gives.
- ``batch-trajectories-panels.png``: one panel per tag on a shared time axis,
  each with its own vertical scale.
- ``batch-trajectories-panels-in-context.png``: the same panels with the other
  54 batches in grey behind batch 54. Only here does the reader see that the
  step in ``Press-1`` comes late and that ``TempC-1`` ends high.

The chapter shows the equivalent Plotly code; the committed figures are these
matplotlib renderings. Batch 54 is drawn in the vermillion of the chapter's
other figures: against the grey of the other batches it clears the data-viz
palette validator's colour-vision check (12.5 Delta E, worst case) where the
aqua of the batch case study does not (7.7).

Usage
-----
    uv run --with numpy --with pandas --with matplotlib python batch-trajectories.py [output_dir] [--data CSV]

Writes the three PNGs into ``output_dir`` (default: this script's own
directory). ``--data`` reads a local copy of ``polymerization.csv`` instead of
downloading it.
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

VERMILLION = "#D55E00"  # batch 54
CONTEXT = "0.5"  # the other batches, drawn thin and transparent so that overlapping lines darken
INK = "#222222"
GRID = "#E3E3E3"
DPI = 300
HERE = pathlib.Path(__file__).parent
URL = "https://openmv.net/file/polymerization.csv"
BATCH = 54

mpl.rcParams.update(
    {
        # The book shows these figures about 650 pixels (6.5 inches) wide, so the text is sized for that.
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 11,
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
    fig.savefig(outdir / name, dpi=DPI)
    plt.close(fig)
    print(f"wrote {outdir / name}")


def one_axis(batch: pd.DataFrame, outdir: pathlib.Path) -> None:
    """Every tag of one batch on one pair of axes, in the plotting library's default colours."""
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    for tag in batch.columns:
        ax.plot(batch.index, batch[tag], linewidth=1.6, label=tag)
    ax.set_xlabel("Sample [aligned time]")
    ax.set_ylabel("Scaled value")
    ax.set_xlim(1, 100)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    save(fig, outdir, "batch-trajectories-one-axis.png")


def panels(batches: dict[int, pd.DataFrame], outdir: pathlib.Path, name: str, *, context: bool) -> None:
    """One panel per tag on a shared time axis; with ``context``, the other batches in grey behind batch 54."""
    tags = list(batches[BATCH].columns)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.6), sharex=True, layout="constrained")
    for ax, tag in zip(axes.ravel(), tags, strict=True):
        ax.grid(color=GRID, linewidth=0.6)
        if context:
            for batch_id, batch in batches.items():
                if batch_id != BATCH:
                    ax.plot(batch.index, batch[tag], color=CONTEXT, linewidth=0.6, alpha=0.2, zorder=2)
        ax.plot(batches[BATCH].index, batches[BATCH][tag], color=VERMILLION, linewidth=2.0, zorder=3)
        ax.set_title(tag)
        ax.set_xlim(1, 100)
        ax.set_xticks([1, 50, 100])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    fig.supxlabel("Sample [aligned time]", fontsize=11, color=INK)
    handles = [Line2D([], [], color=VERMILLION, linewidth=2.0, label=f"batch {BATCH}")]
    if context:
        handles.append(Line2D([], [], color=CONTEXT, linewidth=0.8, alpha=0.6, label=f"the other {len(batches) - 1} batches"))
    # Above the panels, where no trajectory runs.
    fig.legend(handles=handles, loc="outside upper left", ncols=2, frameon=False, handlelength=1.6)
    save(fig, outdir, name)


def main(outdir: pathlib.Path, data: str) -> None:
    table = pd.read_csv(data)
    batches = {int(batch_id): batch.set_index("time").drop(columns="batch_id")
               for batch_id, batch in table.groupby("batch_id")}
    tags = list(batches[BATCH].columns)
    print(f"{len(batches)} batches x {len(tags)} tags x {len(batches[BATCH])} samples = "
          f"{sum(batch.size for batch in batches.values())} values")
    one_axis(batches[BATCH], outdir)
    panels(batches, outdir, "batch-trajectories-panels.png", context=False)
    panels(batches, outdir, "batch-trajectories-panels-in-context.png", context=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", nargs="?", type=pathlib.Path, default=HERE)
    parser.add_argument("--data", default=URL, help="a local copy of polymerization.csv")
    arguments = parser.parse_args()
    main(arguments.output_dir, arguments.data)
