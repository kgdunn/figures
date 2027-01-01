"""Variables of the Kamyr digester in time order, each with its histogram on the same y axis.

The histogram lies on its side at the end of the time series, so a peak in it is read straight across
to the hours that caused it.

Usage: uv run --with matplotlib --with pandas python kamyr-digester-time-and-histogram.py [output folder] [name ...]
The names are columns of the data set; the default is the four that the solution in the book discusses.
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

URL = "https://openmv.net/file/kamyr-digester.csv"
NAMES = ["Lower-HeatT-3", "Upper-HeatT-3", "WeakLiquorF", "ChipMoisture-4"]
BLUE = "#1f5fa8"


def main(out_dir: pathlib.Path, names: list[str]) -> None:
    """Draw one row per variable: the time series, and its histogram against the same axis."""
    digester = pd.read_csv(URL)
    digester.columns = digester.columns.str.strip()
    fig, axes = plt.subplots(len(names), 2, figsize=(9.0, 1.75 * len(names)), width_ratios=[4, 1],
                             sharex="col", sharey="row", squeeze=False)
    for (series, histogram), name in zip(axes, names, strict=True):
        series.plot(digester[name].to_numpy(), color=BLUE, lw=1.1)
        series.set_ylabel(name)
        histogram.hist(digester[name].dropna(), bins=30, orientation="horizontal", color=BLUE)
        histogram.tick_params(left=False)
        for ax in (series, histogram):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="0.9", lw=0.8)
            ax.set_axisbelow(True)
    axes[-1, 0].set_xlabel("Hours from the start")
    axes[-1, 0].set_xlim(0, len(digester))
    axes[-1, 1].set_xticks([10, 20, 30])  # no 0, which would touch the last hour
    axes[-1, 1].set_xlabel("Number of hours")
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout()
    fig.subplots_adjust(wspace=0, hspace=0.14)
    fig.savefig(out_dir / "kamyr-digester-time-and-histogram.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent, sys.argv[2:] or NAMES)
