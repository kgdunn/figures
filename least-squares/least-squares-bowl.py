"""Three lines on the 11-point example, and where they lie on four objective functions.

For the section of the PID book that derives the least squares estimates.

- Top: each line is one point on the bowl of the sum of squares. The least squares line is at the
  lowest point, a line with half its slope is on the side of the valley, and a line with half its
  slope and a higher intercept is near the floor. The second and third have the same slope.
- Bottom: the other objective functions that the text lists, over the same two coefficients, each
  with its own best line (white point) and the least squares line (ring).

The colors are batlow, by F. Crameri (https://doi.org/10.5281/zenodo.1243862). The interactive
version is in the book (``_static/js/interactive/bowl.js``).

Usage
-----
    uv run --with numpy --with matplotlib --with cmcrameri python least-squares-bowl.py [output_dir]

Writes ``least-squares-bowl.png`` into ``output_dir`` (default: this script's own directory).
"""

from __future__ import annotations

import pathlib
import sys
import textwrap
from itertools import combinations

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm
from matplotlib import patheffects
from PIL import Image

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREY = "#666666"
GRID = "#DDDDDD"
BANDS = 14
HALF = 6  # of the 11 points: the median of 11 values is the sixth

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

# Each objective from the errors (one row for each point) and the slope, and the scale on which its
# bowl has straight sides, for evenly spaced contours.
OBJECTIVES = {
    "Sum of squares": (lambda e, b: np.sum(e**2, axis=0), np.sqrt),
    "Sum of fourth powers": (lambda e, b: np.sum(e**4, axis=0), lambda v: v**0.25),
    "Sum of perpendicular distances": (lambda e, b: np.sum(np.abs(e), axis=0) / np.sqrt(1 + b**2), np.array),
    "Sum of absolute errors": (lambda e, b: np.sum(np.abs(e), axis=0), np.array),
    "Median of the squared errors": (lambda e, b: np.median(e**2, axis=0), np.sqrt),
}


def value(name: str, b0, b1):
    """Return an objective function, for numbers or for grids of b0 and b1."""
    b0, b1 = np.asarray(b0, dtype=float), np.asarray(b1, dtype=float)
    shape = (len(X),) + (1,) * b0.ndim
    return OBJECTIVES[name][0](Y.reshape(shape) - b0 - b1 * X.reshape(shape), b1)


def best(name: str) -> tuple[float, float]:
    """Return the best line: a formula, Newton's method, or the lowest of a list that holds it.

    A sum of distances is lowest for a line through two of the points. The median is lowest for the
    middle of the narrowest strip that holds half of the points, parallel to a line through two.
    """
    if name == "Sum of squares":
        b1, b0 = np.polyfit(X, Y, 1)
        return b0, b1
    if name == "Sum of fourth powers":
        design = np.column_stack([np.ones_like(X), X])
        line = np.array(best("Sum of squares"))
        for _ in range(80):  # each step is a third of the way to the least squares line with weights e^2
            e = Y - design @ line
            line = line + np.linalg.lstsq(design * np.abs(e)[:, None], np.abs(e) * e, rcond=None)[0] / 3
        return tuple(line)
    tries = []
    for i, j in combinations(range(len(X)), 2):
        b1 = (Y[j] - Y[i]) / (X[j] - X[i])
        at = np.sort(Y - b1 * X)
        strips = (at[: HALF] + at[HALF - 1 :]) / 2
        tries += [(b0, b1) for b0 in (strips if name.startswith("Median") else [Y[i] - b1 * X[i]])]
    return min(tries, key=lambda line: value(name, *line))


def bowl(ax, name: str) -> None:
    """Shade an objective function over the two coefficients, from its lowest value up."""
    b0, b1 = np.meshgrid(np.linspace(-5.5, 11.5, 500), np.linspace(-0.35, 1.35, 500))
    even = OBJECTIVES[name][1]
    values = even(value(name, b0, b1))
    low = even(value(name, *best(name)))
    levels = low + (values.max() - low) * np.linspace(0, 1, BANDS + 1) ** (1 / 0.6)
    ax.contourf(b0, b1, values, levels=levels, colors=cm.batlow(np.linspace(0, 1, BANDS)), extend="min")
    ax.contour(b0, b1, values, levels=levels[1:-1], colors="white", linewidths=0.5, alpha=0.6)
    ax.set(xlabel="intercept, $b_0$", ylabel="slope, $b_1$")


def main(outdir: pathlib.Path) -> None:
    b0, b1 = best("Sum of squares")
    lines = [
        ("Least squares", b0, b1, BLUE, "-", "o", (14, 6)),
        ("Half the slope", b0, b1 / 2, VERMILLION, (0, (1, 1.5)), "^", (-14, -22)),
        ("Half the slope, higher intercept", Y.mean() - b1 / 2 * X.mean(), b1 / 2, GREY, (0, (6, 3)), "s", (14, -2)),
    ]
    white = [patheffects.withStroke(linewidth=3.5, foreground="#000000AA")]
    fig = plt.figure(figsize=(14, 11.4), layout="constrained")
    rows = fig.add_gridspec(2, 1, height_ratios=[1.45, 1])
    top, bottom = rows[0].subgridspec(1, 2), rows[1].subgridspec(1, 4)
    left, right = fig.add_subplot(top[0]), fig.add_subplot(top[1])

    bowl(right, "Sum of squares")
    right.set_title("Sum of squares")
    ends = np.array([2.0, 16.0])
    for name, a, b, color, style, marker, offset in lines:
        total = float(value("Sum of squares", a, b))
        print(f"{name}: b0 = {a:.2f}, b1 = {b:.2f}, sum of squares = {total:.2f}")
        left.plot(ends, a + b * ends, color=color, linestyle=style, linewidth=2.8, label=f"{name}: sum of squares {total:.1f}")
        right.plot(a, b, marker=marker, markersize=13, color=color, markeredgecolor="white", markeredgewidth=2, zorder=3)
        right.annotate(name.replace(", ", ",\n"), (a, b), xytext=offset, textcoords="offset points", fontsize=14, color="white",
                       ha="left" if offset[0] > 0 else "right", path_effects=white)
    left.plot(X, Y, "o", color="black", markersize=8)
    left.set(xlim=(2, 16), ylim=(2, 14.5), xlabel="x", ylabel="y")
    left.grid(color=GRID)
    left.legend(loc="upper left", fontsize=13, frameon=False)

    for column, name in enumerate(list(OBJECTIVES)[1:]):
        ax = fig.add_subplot(bottom[column])
        bowl(ax, name)
        ax.set_yticks([0, 0.5, 1])
        if column:
            ax.set(ylabel="", yticklabels=[])
        a, b = best(name)
        ax.plot(b0, b1, "o", markersize=13, markerfacecolor="none", markeredgecolor="white", markeredgewidth=2)
        ax.plot(a, b, "o", markersize=6, color="white")
        ax.set_title("\n".join(textwrap.wrap(name, 22)), fontsize=15)
        print(f"{name}: best line b0 = {a:.3f}, b1 = {b:.3f}, value {float(value(name, a, b)):.4f}")
    fig.supxlabel("Bottom row: the white point is the best line for that objective function, and the ring is the least squares line.",
                  fontsize=14)
    path = outdir / "least-squares-bowl.png"
    fig.savefig(path, dpi=150)
    with Image.open(path) as image:  # a palette of 256 colors: a third of the size, for readers on a slow connection
        image.convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
