"""A self-test of graphical perception for the data-visualization chapter of the PID book.

Writes ``perception-self-test.png``: twelve small charts, three each of a bar
plot, a stacked bar plot, a pie chart and a bubble plot. Every chart holds five
values, two of them lettered A and B, and the reader estimates what percentage
the smaller of the two is of the larger. The four chart types ask for four
different visual judgements (position on a common scale, length, angle, area),
which is the comparison Cleveland and McGill made in 1984
(https://doi.org/10.1080/01621459.1984.10478080), so a reader who scores their
own estimates sees how their accuracy changes with the chart type.

No axis carries a number, so the reader can only judge by eye. The values come
from a seeded generator, and ``make_trials`` below is the same code the chapter
shows: the answers the chapter prints are therefore the answers to this image.
Each chart type gets one low, one middle and one high percentage, in a shuffled
order, so that the four rows are equally hard and no answer repeats.

Usage
-----
    uv run --with numpy --with matplotlib python perception-self-test.py [output_dir]

Writes the PNG into ``output_dir`` (default: this script's own directory) and
prints the answers.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

BLUE = "#0072B2"  # the two values to compare
PALE = "#D5D9DE"  # the three values that only complete the chart
INK = "#222222"
GREY = "#666666"
DPI = 300
HERE = pathlib.Path(__file__).parent

CHARTS = ["Bar plot", "Stacked bar plot", "Pie chart", "Bubble plot"]
JUDGED = ["position on a\ncommon scale", "length", "angle", "area"]
BANDS = [(15, 35), (35, 60), (60, 85)]  # a low, a middle and a high percentage for each chart type


def make_trials(seed: int = 1984) -> list[list[tuple[np.ndarray, list[str]]]]:
    """Return, for each chart type, three trials of five values and their letters ("A", "B" or "")."""
    rng = np.random.default_rng(seed)

    def trial(low: float, high: float) -> tuple[np.ndarray, list[str]]:
        values = rng.uniform(20, 60, size=5)
        left, right = sorted(rng.choice(5, size=2, replace=False))
        larger, smaller = rng.permutation([left, right])
        values[larger] = rng.uniform(45, 60)
        values[smaller] = values[larger] * rng.uniform(low, high) / 100
        letters = [""] * 5
        letters[left], letters[right] = "A", "B"
        return values, letters

    return [[trial(*band) for band in rng.permutation(BANDS)] for _ in CHARTS]


def answer(values: np.ndarray, letters: list[str]) -> str:
    """Which letter is the smaller value, and its percentage of the larger."""
    a, b = values[letters.index("A")], values[letters.index("B")]
    return f"{'A' if a < b else 'B'} {100 * min(a, b) / max(a, b):.0f}%"


def colours(letters: list[str]) -> list[str]:
    return [BLUE if letter else PALE for letter in letters]


def letter(ax, x: float, y: float, text: str, *, va: str) -> None:
    ax.annotate(text, (x, y), xytext=(0, 5 if va == "bottom" else -5), textcoords="offset points",
                ha="center", va=va, fontsize=13, fontweight="bold", color=INK)


def bar_plot(ax, values: np.ndarray, letters: list[str]) -> None:
    ax.bar(range(5), values, width=0.62, color=colours(letters))
    ax.axhline(0, color=INK, linewidth=0.8)
    for x, text in enumerate(letters):
        letter(ax, x, 0, text, va="top")
    ax.set_xlim(-0.8, 4.8)
    ax.set_ylim(-9, 64)


def stacked_bar_plot(ax, values: np.ndarray, letters: list[str]) -> None:
    left = np.cumsum(values) - values
    ax.barh(0, values, left=left, height=0.42, color=colours(letters), edgecolor="white", linewidth=2)
    for start, width, text in zip(left, values, letters, strict=True):
        letter(ax, start + width / 2, 0.21, text, va="bottom")
    ax.set_xlim(-0.02 * values.sum(), 1.02 * values.sum())
    ax.set_ylim(-0.75, 0.9)


def pie_chart(ax, values: np.ndarray, letters: list[str]) -> None:
    ax.pie(values, colors=colours(letters), startangle=90, counterclock=False, radius=1.0,
           wedgeprops={"edgecolor": "white", "linewidth": 2},
           labels=letters, labeldistance=1.14,
           textprops={"fontsize": 13, "fontweight": "bold", "color": INK, "ha": "center", "va": "center"})
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.3, 1.3)


def bubble_plot(ax, values: np.ndarray, letters: list[str]) -> None:
    # scatter's ``s`` is the marker's area in points squared, so the area carries the value.
    # The scale keeps the largest circle narrower than the gap between centres: no circle hides another.
    scale = 16.0
    ax.scatter(range(5), [0] * 5, s=scale * values, color=colours(letters), linewidths=0)
    for x, (value, text) in enumerate(zip(values, letters, strict=True)):
        radius_points = np.sqrt(scale * value / np.pi)
        ax.annotate(text, (x, 0), xytext=(0, -radius_points - 5), textcoords="offset points",
                    ha="center", va="top", fontsize=13, fontweight="bold", color=INK)
    ax.set_xlim(-0.75, 4.75)
    ax.set_ylim(-1, 1)


DRAW = [bar_plot, stacked_bar_plot, pie_chart, bubble_plot]


def main(outdir: pathlib.Path) -> None:
    trials = make_trials()
    fig, axes = plt.subplots(4, 3, figsize=(11, 7.6), height_ratios=[1.25, 0.7, 1.45, 0.7])
    fig.subplots_adjust(left=0.2, right=0.99, top=0.99, bottom=0.01, wspace=0.08, hspace=0.12)
    for row, (chart, judged, draw) in enumerate(zip(CHARTS, JUDGED, DRAW, strict=True)):
        for ax, (values, letters) in zip(axes[row], trials[row], strict=True):
            draw(ax, values, letters)
            ax.axis("off")
        middle = (axes[row, 0].get_position().y0 + axes[row, 0].get_position().y1) / 2
        fig.text(0.015, middle + 0.012, chart, fontsize=16, fontweight="bold", color=INK, va="bottom")
        fig.text(0.015, middle, judged, fontsize=13, color=GREY, va="top", linespacing=1.25)
        print(f"{chart:17}", "  ".join(answer(values, letters) for values, letters in trials[row]))
    fig.savefig(outdir / "perception-self-test.png", dpi=DPI)
    plt.close(fig)
    print(f"wrote {outdir / 'perception-self-test.png'}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
