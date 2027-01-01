"""Leave out one point at a time, with correlated and with uncorrelated x variables.

For the multiple linear regression section of the PID book, and drawn from its worked example of
six observations. In the left column the data are those of the text, where the correlation between
the two x variables is -0.97. In the right column only that correlation is changed, to zero: the
spread of each variable, the slopes with all six points and the errors are the same.

- Top: the settings on the floor, and six planes, each fitted without one of the points. The one
  without point 2 is orange.
- Bottom: the two slopes of each refit, and those with all six points (black).

The interactive version is in the book (``_static/js/interactive/plane.js``).

Usage
-----
    uv run --with numpy --with matplotlib --with pillow python correlated-predictors.py [output_dir]

Writes ``correlated-predictors.png`` into ``output_dir`` (default: this script's own directory).
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREY = "#666666"
GRID = "#DDDDDD"
MARKED = 1  # point 2, whose refit is orange
SIDE, TALL = 6.0, 10.0  # the scale of the floor, and half the height of the box
FLOOR = np.array([5.0, 6.8])  # half its width in x1 and in x2, which holds every setting

mpl.rcParams.update(
    {
        "font.size": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 16,
        "axes.axisbelow": True,
    }
)


def book_data() -> tuple[np.ndarray, np.ndarray]:
    """The six rows of the text, centered."""
    x = np.array([[1, 3, 4, 7, 9, 9], [9, 9, 6, 3, 1, 2]], dtype=float).T
    y = np.array([3, 5, 6, 8, 7, 10], dtype=float)
    return x - x.mean(axis=0), y - y.mean()


def with_correlation(r: float | None) -> np.ndarray:
    """The settings of the text with another correlation between x1 and x2; None keeps the book's."""
    x, _ = book_data()
    if r is None:
        return x
    size = np.linalg.norm(x, axis=0)
    along = x[:, 0] / size[0]
    across = x[:, 1] - (x[:, 1] @ along) * along
    across /= np.linalg.norm(across)
    return np.column_stack([x[:, 0], size[1] * (r * along + np.sqrt(1 - r**2) * across)])


def project(x1, y, x2) -> np.ndarray:
    """From the three variables to the page: the view that the interactive version starts with."""
    turn, tilt = -0.62, 0.42
    p, q, up = np.asarray(x1) / SIDE, np.asarray(x2) / SIDE, np.asarray(y) / TALL
    deep = p * np.sin(turn) + q * np.cos(turn)
    across = 0.9 * (p * np.cos(turn) - q * np.sin(turn))
    return np.array([across, up * np.cos(tilt) - 0.9 * deep * np.sin(tilt)])


def cut_plane(level: float, slopes: np.ndarray) -> np.ndarray:
    """The corners (x1, x2) of the plane over the floor, cut off where it leaves the box."""
    corners = [np.array(c, dtype=float) * FLOOR for c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for sign in (1, -1):
        kept = []
        for here, after in zip(corners, corners[1:] + corners[:1]):
            a, b = TALL - sign * (level + slopes @ here), TALL - sign * (level + slopes @ after)
            if a >= 0:
                kept.append(here)
            if (a >= 0) != (b >= 0):
                kept.append(here + a / (a - b) * (after - here))
        corners = kept
    return np.array(corners)


def refits(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The height in the middle and both slopes of the plane, without each of the points."""
    design = np.column_stack([np.ones(len(y)), x])
    return np.array([np.linalg.lstsq(np.delete(design, i, 0), np.delete(y, i), rcond=None)[0] for i in range(len(y))])


def space(ax, x: np.ndarray, fits: np.ndarray) -> None:
    """Draw the settings on the floor, and the plane of each refit."""
    floor = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * FLOOR
    ax.fill(*project(floor[:, 0], -TALL, floor[:, 1]), color="#EEEEEE")
    (a, b) = FLOOR
    for k in (-1, 0, 1):
        ax.plot(*project([k * a, k * a], -TALL, [-b, b]), color="#BBBBBB", linewidth=0.8)
        ax.plot(*project([-a, a], -TALL, [k * b, k * b]), color="#BBBBBB", linewidth=0.8)
    for i in [*(k for k in range(len(fits)) if k != MARKED), MARKED]:  # the marked one on top
        level, *slopes = fits[i]
        corners = cut_plane(level, np.array(slopes))
        sheet = project(corners[:, 0], level + corners @ slopes, corners[:, 1])
        color = VERMILLION if i == MARKED else BLUE
        ax.fill(*sheet, facecolor=color, alpha=0.1)
        ax.fill(*sheet, fill=False, edgecolor=color, linewidth=1.8)
    for i, place in enumerate(x):
        at = project(place[0], -TALL, place[1])
        color = VERMILLION if i == MARKED else "black"
        ax.plot(*at, "o", color=color, markersize=8)
        ax.annotate(str(i + 1), at, xytext=(8, 2), textcoords="offset points", color=color, fontsize=14)
    for name, place in (("$x_1$", (0, -TALL, b * 1.18)), ("$x_2$", (a * 1.25, -TALL, 0))):
        ax.annotate(name, project(*place), ha="center", va="center", fontsize=16)
    ax.set(xlim=(-1.35, 1.35), ylim=(-1.45, 1.42))
    ax.set_aspect("equal")
    ax.axis("off")


def slopes_plot(ax, fits: np.ndarray, best: np.ndarray, offsets: dict[int, tuple[int, int]]) -> None:
    """Draw the two slopes of every refit, and those with all the points."""
    ax.grid(color=GRID, linewidth=0.8)
    for i, (_, b1, b2) in enumerate(fits):
        color = VERMILLION if i == MARKED else BLUE
        ax.plot([best[0], b1], [best[1], b2], color=color, linewidth=1.5, alpha=0.6)
        ax.plot(b1, b2, "o", color=color, markersize=9)
        ax.annotate(f"without {i + 1}" if i == MARKED else str(i + 1), (b1, b2), xytext=offsets.get(i, (0, 10)),
                    textcoords="offset points", ha="center", va="center", color=color, fontsize=14)
    ax.plot(*best, "o", color="black", markersize=9)
    low, high = fits[:, 1].min(), fits[:, 1].max()
    ax.annotate(f"$b_1$ from {low:.2f} to {high:.2f}", (0.03, 0.93), xycoords="axes fraction", fontsize=15)
    ax.set(xlim=(-0.3, 3.1), ylim=(-0.7, 2.7), xticks=range(4), yticks=range(3), xlabel="slope $b_1$", ylabel="slope $b_2$")


def main(outdir: pathlib.Path) -> None:
    fig = plt.figure(figsize=(13, 12))
    x, y = book_data()
    best = np.linalg.solve(x.T @ x, x.T @ y)
    errors = y - x @ best
    # Where each number stands beside its point, in the left and the right column.
    offsets = ({0: (-14, 6), 1: (-46, 0), 2: (15, 2), 3: (-8, 14), 4: (6, -15), 5: (-14, 0)},
               {0: (-15, 6), 1: (0, 16), 2: (16, 4), 3: (9, 18), 4: (15, 0), 5: (-14, -6)})
    for column, r in enumerate((None, 0.0)):
        x = with_correlation(r)
        fits = refits(x, x @ best + errors)
        actual = np.corrcoef(x.T)[0, 1]
        print(f"correlation {actual:.2f}: " + ", ".join(f"without {i + 1} ({b1:.2f}, {b2:.2f})" for i, (_, b1, b2) in enumerate(fits)))
        top = fig.add_subplot(2, 2, 1 + column)
        space(top, x, fits)
        name = "0" if abs(actual) < 0.005 else f"{actual:.2f}"
        top.set_title(f"Correlation between $x_1$ and $x_2$: {name}", fontsize=17)
        slopes_plot(fig.add_subplot(2, 2, 3 + column), fits, best, offsets[column])
    fig.tight_layout()
    path = outdir / "correlated-predictors.png"
    fig.savefig(path, dpi=150)
    with Image.open(path) as image:  # a palette of 256 colors, for readers on a slow connection
        image.convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
