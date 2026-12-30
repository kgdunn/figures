"""One time-series plot under two titles, for an exercise of the data-visualization chapter of the PID book.

The chapter says that a title tells the reader what to see in a plot, so the plot
has to show what the title claims. The exercise lets the reader meet that effect:
both panels of this figure draw the same line on the same axes, the temperature
at the front left of a room over three days, and only the title differs.

- left: "The temperature of the room varied by almost 8 K in three days";
- right: "The temperature of the room stayed within 2% of 295 K".

Both titles are true of the line. It runs from 290.2 K to 298.1 K, a range of
7.9 K, and its lowest value is 1.6% below 295 K. The script checks both
statements before it draws, so the figure cannot be saved with a false title.

Data: ``../examples/room-temperature/room-temperature.csv``, one row for each
half-hour reading, 144 rows. That copy holds the four temperatures and not the
times. The file at https://openmv.net/info/room-temperature has both: the first
reading is at 11:30 on 11 April 2010 and the readings are 30 minutes apart, so
the script builds the times from that start.

The chapter shows the equivalent Plotly code; the committed figure is this
matplotlib rendering.

Usage
-----
    uv run --with pandas --with matplotlib python one-plot-two-titles.py [output_dir]

Writes ``one-plot-two-titles.png`` into ``output_dir`` (default: this script's
own directory).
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

BLUE = "#0072B2"
INK = "#222222"
GRID = "#DDDDDD"
DPI = 200  # 2000 pixels wide: enough for the 900 pixels the book shows it at, on a dense screen
HERE = pathlib.Path(__file__).parent
DATA = HERE.parent / "examples" / "room-temperature" / "room-temperature.csv"
START = "2010-04-11 11:30"  # the first reading in the published file; one reading every 30 minutes
REFERENCE = 295  # kelvin: the round number near the average of the series, 294.5 K
TITLES = (
    "The temperature of the room varied\nby almost 8 K in three days",
    "The temperature of the room stayed\nwithin 2% of 295 K",
)

mpl.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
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


def main(outdir: pathlib.Path) -> None:
    room = pd.read_csv(DATA)
    when = pd.Series(pd.date_range(START, periods=len(room), freq="30min"))
    front_left = room["FrontLeft"]

    low, high = front_left.min(), front_left.max()
    furthest = max(high - REFERENCE, REFERENCE - low) / REFERENCE
    print(f"{low:.1f} K to {high:.1f} K: a range of {high - low:.1f} K; at most {furthest:.1%} from {REFERENCE} K")
    assert 7.5 < high - low < 8, "the left title no longer holds"
    assert furthest < 0.02, "the right title no longer holds"
    assert (when.iloc[-1] - when.iloc[0]).days in (2, 3), "the series no longer covers three days"

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    for ax, title in zip(axes, TITLES, strict=True):
        ax.plot(when, front_left, color=BLUE, linewidth=1.6)
        ax.set_title(title, loc="left", pad=10)
        ax.set_ylim(290, 299)
        ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(2))
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(length=3)
        ax.set_xlabel("Date in 2010 (each tick is at midnight)")
    axes[0].set_ylabel("Temperature at the front left [K]")
    save(fig, outdir, "one-plot-two-titles.png")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
