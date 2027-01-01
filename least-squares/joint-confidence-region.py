"""The joint confidence region of two regression coefficients, beside their separate intervals.

For the multiple linear regression section of the PID book, and drawn from its worked example of
six observations. The two x variables are strongly correlated (-0.97), so the estimates of the two
coefficients are as well.

- The rectangle holds the pairs (b1, b2) for which each value is inside its own 95% interval.
- The ellipse is the joint 95% confidence region: the pairs that the data support together.
- Pair A is inside the rectangle and outside the ellipse; pair B is the reverse.

The chapter shows the equivalent Plotly code; the committed figure is this matplotlib rendering.

Usage
-----
    uv run --with numpy --with scipy --with matplotlib python joint-confidence-region.py [output_dir]

Writes ``joint-confidence-region.png`` into ``output_dir`` (default: this script's own directory).
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy import stats

BLUE, BLUE_FILL = "#0072B2", "#D6E8F4"
VERMILLION = "#D55E00"
GREY = "#666666"
GRID = "#DDDDDD"
HERE = pathlib.Path(__file__).parent
PAIRS = {"A": (0, 1), "B": (4, 3)}

mpl.rcParams.update(
    {
        "font.size": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 16,
        "axes.axisbelow": True,
    }
)


def main(outdir: pathlib.Path) -> None:
    x = np.array([[1, 3, 4, 7, 9, 9], [9, 9, 6, 3, 1, 2]], dtype=float).T
    y = np.array([3, 5, 6, 8, 7, 10], dtype=float)
    x, y = x - x.mean(axis=0), y - y.mean()
    xtx = x.T @ x
    b = np.linalg.solve(xtx, x.T @ y)
    freedom = len(y) - 2 - 1  # two slopes, and the mean that was subtracted
    variance = np.sum((y - x @ b) ** 2) / freedom
    half = stats.t.ppf(0.975, freedom) * np.sqrt(variance * np.diag(np.linalg.inv(xtx)))
    bound = 2 * variance * stats.f.ppf(0.95, 2, freedom)

    # The ellipse: a circle, stretched by the square root of the inverse of X'X.
    angle = np.linspace(0, 2 * np.pi, 400)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    ellipse = b[:, None] + np.sqrt(bound) * np.linalg.cholesky(np.linalg.inv(xtx)) @ circle
    print(f"b = {b.round(2)}, half-widths of the intervals {half.round(2)}")
    for name, pair in PAIRS.items():
        offset = np.array(pair) - b
        print(f"{name} {pair}: in both intervals {np.all(np.abs(offset) < half)}, "
              f"in the joint region {offset @ xtx @ offset < bound}")

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.grid(color=GRID, linewidth=0.8)
    ax.fill(*ellipse, color=BLUE_FILL, zorder=1)
    ax.plot(*ellipse, color=BLUE, linewidth=2.2, zorder=3)
    ax.add_patch(Rectangle(b - half, *(2 * half), fill=False, edgecolor=VERMILLION, linewidth=2.2,
                           linestyle="--", zorder=3))
    ax.plot(*b, "o", color="black", markersize=8, zorder=4)
    ax.annotate("estimate", b, xytext=(1.9, -0.6), ha="left", va="center", zorder=5,
                arrowprops={"arrowstyle": "-", "color": "black", "linewidth": 1, "shrinkB": 6})
    for (name, pair), side in zip(PAIRS.items(), (-1, 1), strict=True):
        ax.plot(*pair, "D", color="white", markeredgecolor="black", markeredgewidth=1.6, markersize=9, zorder=4)
        ax.annotate(name, pair, xytext=(side * 20, 0), textcoords="offset points", ha="center", va="center",
                    fontsize=16, zorder=5)
    ax.annotate("joint 95% region", (-1.9, -2.75), color=BLUE, ha="left", va="top")
    ax.annotate("both separate\n95% intervals", (b[0] + half[0] - 0.08, b[1] - half[1] + 0.12), color=VERMILLION,
                ha="right", va="bottom")
    ax.set_xlim(-2.6, 4.9)
    ax.set_ylim(-3.2, 4.3)
    ax.set_aspect("equal")
    ax.set_xlabel("$b_1$")
    ax.set_ylabel("$b_2$")
    fig.tight_layout()
    fig.savefig(outdir / "joint-confidence-region.png", dpi=150)
    print(f"wrote {outdir / 'joint-confidence-region.png'}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
