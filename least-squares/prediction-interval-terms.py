"""The true prediction interval and the naive one, and the three terms of the variance behind them.

For the section of the PID book on the prediction error of a new y value.

- Left: the 11-point example with its least squares line. The true prediction interval gets wider away
  from the mean of x. The naive interval, two standard errors on each side, has the same width everywhere.
- Right: the three terms in the variance of the prediction error, in units of S_E^2, at the mean of x and
  at x = 17. The first two are the same at both places. The naive interval has the first term only.

The interactive version is in the book (``_static/js/interactive/prediction.js``).

Usage
-----
    uv run --with numpy --with scipy --with matplotlib python prediction-interval-terms.py [output_dir]

Writes ``prediction-interval-terms.png`` into ``output_dir`` (default: this script's own directory).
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
GREY = "#666666"
GRID = "#DDDDDD"

X = np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], dtype=float)
Y = np.array([8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68])
PLACES = (9, 17)

mpl.rcParams.update(
    {
        "font.size": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 17,
        "axes.axisbelow": True,
    }
)

SLOPE, INTERCEPT = np.polyfit(X, Y, 1)
RESIDUALS = Y - INTERCEPT - SLOPE * X
SE = np.sqrt(RESIDUALS @ RESIDUALS / (len(X) - 2))
NAIVE = 2 * SE


def terms(x) -> tuple:
    """Return the three terms of the variance of the prediction error at x, in units of S_E^2."""
    return 1.0, 1 / len(X), (x - X.mean()) ** 2 / np.sum((X - X.mean()) ** 2)


def true_width(x):
    """Return the half-width of the 95% prediction interval at x."""
    return stats.t.ppf(0.975, len(X) - 2) * SE * np.sqrt(sum(terms(x)))


def main(outdir: pathlib.Path) -> None:
    fig = plt.figure(figsize=(14, 6.8), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[2.3, 1, 1])
    left = fig.add_subplot(grid[0])

    x = np.linspace(0, 20, 201)
    line = INTERCEPT + SLOPE * x
    left.fill_between(x, line - true_width(x), line + true_width(x), color=BLUE, alpha=0.1, linewidth=0)
    for sign in (1, -1):
        left.plot(x, line + sign * true_width(x), color=BLUE, linewidth=2.8, label="true prediction interval" if sign > 0 else None)
        left.plot(x, line + sign * NAIVE, color=VERMILLION, linewidth=2.4, linestyle=(0, (5, 3)),
                  label="naive interval, $\\pm 2\\,S_E$: the same width at every x" if sign > 0 else None)
    left.plot(x, line, color="black", linewidth=2)
    left.plot(X, Y, "o", color="black", markersize=8, zorder=3)
    for place in PLACES:
        y = INTERCEPT + SLOPE * place
        for half, color, aside in ((true_width(place), BLUE, -0.14), (NAIVE, VERMILLION, 0.14)):
            left.plot([place + aside] * 2, [y - half, y + half], color=color, linewidth=5, solid_capstyle="butt")
        left.plot(place, y, "o", markersize=11, markerfacecolor="white", markeredgecolor="black", markeredgewidth=2, zorder=4)
        top = y + true_width(place)
        for half, color, rise in ((true_width(place), BLUE, 24), (NAIVE, VERMILLION, 6)):
            left.annotate(f"± {half:.2f}", (place, top), xytext=(4, rise), textcoords="offset points", ha="right", color=color, fontsize=14)
    left.axvline(X.mean(), ymax=(INTERCEPT + SLOPE * X.mean() + 2) / 24, color=GREY, linestyle=":", linewidth=1.5, zorder=0)
    left.annotate("mean of x", (X.mean(), -2), xytext=(6, 6), textcoords="offset points", color=GREY, fontsize=14)
    left.set(xlim=(0, 20), ylim=(-2, 22), xticks=range(0, 21, 5), xlabel="x", ylabel="y")
    left.grid(color=GRID)
    left.legend(loc="upper left", fontsize=14, frameon=False)

    labels = ["1", "$\\dfrac{1}{n}$", "$\\dfrac{(x_* - \\overline{x})^2}{\\sum_j (x_j - \\overline{x})^2}$"]
    for column, place in enumerate(PLACES):
        ax = fig.add_subplot(grid[1 + column])
        values = terms(place)
        bars = ax.bar(range(3), values, width=0.6, color=[VERMILLION, BLUE, BLUE])
        for bar, value, text in zip(bars, values, ("1", *(f"{v:.3f}" if v else "0" for v in values[1:])), strict=True):
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 5), textcoords="offset points", ha="center")
        ax.set_xticks(range(3), labels, fontsize=14)
        ax.set(ylim=(0, 1.15), yticks=[0, 0.5, 1], title=f"At x = {place}" + (", the mean of x" if place == X.mean() else ""))
        ax.title.set_fontsize(15)
        ax.tick_params(axis="x", length=0)
        if column:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Terms of the variance, in units of $S_E^2$", fontsize=15)
        print(f"x = {place}: terms {values[0]:.0f} + {values[1]:.3f} + {values[2]:.3f}, true ± {true_width(place):.2f}, naive ± {NAIVE:.2f}")
    path = outdir / "prediction-interval-terms.png"
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
