"""One month of distillate flow in time order, with its histogram on the same y axis.

Every minute is drawn in grey, and the median of each day as a step on top. The histogram lies on its
side at the end of the time series, so a peak in it is read straight across to the days that caused it.

Usage: uv run --with matplotlib --with pandas python distillate-flow.py [output folder]
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GREY, ORANGE = "0.55", "#c55a11"


def main(out_dir: pathlib.Path) -> None:
    """Draw the flow, its daily median and its histogram."""
    flow = pd.read_csv("https://openmv.net/file/distillate-flow.csv")["Flow"]
    day = 1 + np.arange(len(flow)) / (24 * 60)
    daily = flow.groupby(day.astype(int)).median()
    fig, (series, histogram) = plt.subplots(1, 2, figsize=(9.0, 4.2), width_ratios=[4, 1], sharey=True)
    series.plot(day, flow, color=GREY, lw=0.5)
    series.plot(np.repeat([*daily.index, daily.index[-1] + 1], 2)[1:-1], np.repeat(daily.to_numpy(), 2), color=ORANGE, lw=2.2, label="median of each day")
    series.set(xlabel="Day of March", ylabel="Flow", xlim=(1, 32), ylim=(-15, 1010), xticks=[1, 5, 10, 15, 20, 25, 30])
    series.legend(frameon=False, loc="upper center")
    histogram.hist(flow, bins=np.arange(0, 1001, 10), orientation="horizontal", color=GREY)
    histogram.set_xlabel("Number of minutes")
    histogram.set_xticks([3000, 6000])  # no 0, which would touch the last day
    histogram.tick_params(left=False)
    for ax in (series, histogram):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0)
    fig.savefig(out_dir / "distillate-flow.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
