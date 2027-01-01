"""Fifty repeats of one experiment: the fitted lines, and the confidence interval of each slope.

For the section of the PID book on confidence intervals of the least squares coefficients. The
truth is y = 3 + 0.5 x with an error of standard deviation 1.237, at the 11 x values of the
chapter's example, so that each interval can be checked against the true slope. The interactive
version is in the book (``_static/js/interactive/repeats.js``).

Usage
-----
    uv run --with numpy --with scipy --with matplotlib python repeated-experiments.py [output_dir]

Writes ``repeated-experiments.png`` into ``output_dir`` (default: this script's own directory).
The data are seeded, so the committed image regenerates exactly. The seed is one for which a typical
number of the 50 intervals, 3, misses the true slope: 2.5 are expected.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GRID = "#DDDDDD"
SLOPE, INTERCEPT, ERROR = 0.5, 3.0, 1.237
X = np.arange(4.0, 15.0)
REPEATS = 50
SEED = 6

mpl.rcParams.update(
    {
        "font.size": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 17,
        "axes.axisbelow": True,
    }
)


def repeat(rng: np.random.Generator) -> tuple[np.ndarray, float, float, float]:
    """Measure y again at the same x values; return y, the intercept, the slope and its half-width."""
    y = INTERCEPT + SLOPE * X + rng.normal(0, ERROR, len(X))
    slope, intercept = np.polyfit(X, y, 1)
    residuals = y - intercept - slope * X
    standard_error = np.sqrt(residuals @ residuals / (len(X) - 2) / np.sum((X - X.mean()) ** 2))
    return y, intercept, slope, stats.t.ppf(0.975, len(X) - 2) * standard_error


def main(outdir: pathlib.Path) -> None:
    rng = np.random.default_rng(SEED)
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.6))
    grid = np.array([1.0, 17.0])
    misses = 0
    for row in range(REPEATS):
        y, intercept, slope, half = repeat(rng)
        missed = abs(slope - SLOPE) > half
        misses += missed
        color = VERMILLION if missed else BLUE
        left.plot(grid, intercept + slope * grid, color=color, alpha=0.9 if missed else 0.25, linewidth=1.3)
        right.plot([slope - half, slope + half], [row, row], color=color, linewidth=2.2)
        right.plot(slope, row, "o", color=color, markersize=4)
    left.plot(X, y, "o", color="black", markersize=7, label="Data of the last repeat")
    left.plot(grid, INTERCEPT + SLOPE * grid, color="black", linestyle="--", linewidth=2.2, label="The true line")
    left.set(xlim=(1, 17), ylim=(0, 15), xlabel="x", ylabel="y")
    left.legend(loc="upper left", fontsize=13, frameon=False)
    left.grid(color=GRID)
    right.axvline(SLOPE, color="black", linestyle="--", linewidth=2.2)
    right.set(xlabel="Slope, with its 95% confidence interval", ylabel="Repeat")
    right.grid(axis="x", color=GRID)
    print(f"{misses} of {REPEATS} intervals miss the true slope")
    fig.tight_layout()
    path = outdir / "repeated-experiments.png"
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
