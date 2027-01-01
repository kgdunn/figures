"""Three lines on the 11-point example, and where they lie on the least squares objective function.

For the section of the PID book that derives the least squares estimates. Each line is one point
on the bowl: the least squares line at the lowest point, a line with half its slope on the side
of the valley, and a line with half its slope and a higher intercept near the floor. The second
and third have the same slope. The interactive version is in the book
(``_static/js/interactive/bowl.js``).

Usage
-----
    uv run --with numpy --with matplotlib python least-squares-bowl.py [output_dir]

Writes ``least-squares-bowl.png`` into ``output_dir`` (default: this script's own directory).
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREY = "#666666"
GRID = "#DDDDDD"

X = np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], dtype=float)
Y = np.array([8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68])

mpl.rcParams.update(
    {
        "font.size": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 17,
        "axes.axisbelow": True,
    }
)


def sum_of_squares(b0, b1):
    """Return the objective function, for numbers or for grids of b0 and b1."""
    return sum((y - b0 - b1 * x) ** 2 for x, y in zip(X, Y))


def main(outdir: pathlib.Path) -> None:
    b1, b0 = np.polyfit(X, Y, 1)
    lines = [
        ("Least squares", b0, b1, BLUE, "-", "o", (-16, -24), "right"),
        ("Half the slope", b0, b1 / 2, VERMILLION, (0, (1, 1.5)), "^", (-16, -6), "right"),
        ("Half the slope, higher intercept", Y.mean() - b1 / 2 * X.mean(), b1 / 2, GREY, (0, (6, 3)), "s",
         (16, 6), "left"),
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.6))

    grid = np.array([2.0, 16.0])
    for name, a, b, color, style, marker, offset, side in lines:
        total = sum_of_squares(a, b)
        print(f"{name}: b0 = {a:.2f}, b1 = {b:.2f}, sum of squares = {total:.2f}")
        left.plot(grid, a + b * grid, color=color, linestyle=style, linewidth=2.6,
                  label=f"{name}: sum of squares {total:.1f}")
        right.plot(a, b, marker=marker, markersize=13, color=color, markeredgecolor="white",
                   markeredgewidth=1.5, linestyle="none", zorder=3)
        right.annotate(name, (a, b), xytext=offset, textcoords="offset points", fontsize=14, ha=side,
                       bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
    left.plot(X, Y, "o", color="black", markersize=8)
    left.set(xlim=(2, 16), ylim=(2, 14.5), xlabel="x", ylabel="y")
    left.grid(color=GRID)
    left.legend(loc="upper left", fontsize=13, frameon=False)

    a_grid, b_grid = np.meshgrid(np.linspace(-6, 15, 300), np.linspace(-0.4, 1.4, 300))
    levels = [15, 18, 25, 40, 60, 90, 130, 180, 250, 340]
    values = sum_of_squares(a_grid, b_grid)
    right.contourf(a_grid, b_grid, values, levels=[0, *levels], cmap="Blues_r", alpha=0.55)
    right.contour(a_grid, b_grid, values, levels=levels, colors=BLUE, linewidths=0.9)
    right.set(xlabel="intercept, $b_0$", ylabel="slope, $b_1$")
    fig.tight_layout()
    path = outdir / "least-squares-bowl.png"
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
