"""Six points and the plane through them, with correlated and with uncorrelated x variables.

For the multiple linear regression section of the PID book, and drawn from its worked example of
six observations. In the left column the data are those of the text, where the correlation between
the two x variables is -0.97. In the right column only that correlation is changed, to zero: the
spread of each variable, the best slopes and the errors are the same.

- Top: the points, their shadow on the floor, the best plane (blue), a second plane of which both
  slopes are larger (orange, pair B of the text), and the distance of each point to that plane.
- Bottom: the joint 95% confidence region of the two slopes, with both planes marked as points.

The interactive version is in the book (``_static/js/interactive/plane.js``).

Usage
-----
    uv run --with numpy --with scipy --with matplotlib python correlated-predictors.py [output_dir]

Writes ``correlated-predictors.png`` into ``output_dir`` (default: this script's own directory).
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

BLUE, BLUE_FILL = "#0072B2", "#D6E8F4"
VERMILLION = "#D55E00"
GRID = "#DDDDDD"
PAIR_B = np.array([4.0, 3.0])
SIDE, TALL = 6.0, 8.0  # of the box: half its width, and half its height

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


def with_correlation(r: float | None) -> tuple[np.ndarray, np.ndarray]:
    """The same data with another correlation between x1 and x2; None keeps the book's."""
    x, y = book_data()
    if r is None:
        return x, y
    b = np.linalg.solve(x.T @ x, x.T @ y)
    errors = y - x @ b
    size = np.linalg.norm(x, axis=0)
    along = x[:, 0] / size[0]
    across = x[:, 1] - (x[:, 1] @ along) * along
    across /= np.linalg.norm(across)
    x = np.column_stack([x[:, 0], size[1] * (r * along + np.sqrt(1 - r**2) * across)])
    return x, x @ b + errors


def project(x1, y, x2) -> np.ndarray:
    """From the three variables to the page: the view that the interactive version starts with."""
    turn, tilt = -0.62, 0.42
    p, q, up = np.asarray(x1) / SIDE, np.asarray(x2) / SIDE, np.asarray(y) / TALL
    deep = p * np.sin(turn) + q * np.cos(turn)
    across = 0.9 * (p * np.cos(turn) - q * np.sin(turn))
    return np.array([across, up * np.cos(tilt) - 0.9 * deep * np.sin(tilt)])


def cut_plane(slopes: np.ndarray) -> np.ndarray:
    """The corners (x1, x2) of the plane over the floor, cut off where it leaves the box."""
    corners = [np.array(c, dtype=float) * SIDE for c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for sign in (1, -1):
        kept = []
        for here, after in zip(corners, corners[1:] + corners[:1]):
            a, b = TALL - sign * (slopes @ here), TALL - sign * (slopes @ after)
            if a >= 0:
                kept.append(here)
            if (a >= 0) != (b >= 0):
                kept.append(here + a / (a - b) * (after - here))
        corners = kept
    return np.array(corners)


def space(ax, x: np.ndarray, y: np.ndarray, b: np.ndarray) -> None:
    """Draw the points, their shadow on the floor, both planes, and each point's distance to plane B."""
    floor = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * SIDE
    ax.fill(*project(floor[:, 0], -TALL, floor[:, 1]), color="#EEEEEE")
    for k in (-SIDE, 0, SIDE):
        ax.plot(*project([k, k], -TALL, [-SIDE, SIDE]), color="#BBBBBB", linewidth=0.8)
        ax.plot(*project([-SIDE, SIDE], -TALL, [k, k]), color="#BBBBBB", linewidth=0.8)
    for slopes, color in ((b, BLUE), (PAIR_B, VERMILLION)):
        corners = cut_plane(slopes)
        ax.fill(*project(corners[:, 0], corners @ slopes, corners[:, 1]), facecolor=color, alpha=0.2)
        ax.fill(*project(corners[:, 0], corners @ slopes, corners[:, 1]), fill=False, edgecolor=color, linewidth=1.8)
    for (x1, x2), yi in zip(x, y):
        on = np.clip(PAIR_B @ (x1, x2), -TALL, TALL)
        ax.plot(*project([x1, x1], [yi, on], [x2, x2]), color=VERMILLION, linewidth=3)
    ax.plot(*project(x[:, 0], -TALL, x[:, 1]), "o", color="#999999", markersize=6)
    ax.plot(*project(x[:, 0], y, x[:, 1]), "o", color="black", markersize=9)
    for name, place in (("$x_1$", (0, -TALL, SIDE * 1.2)), ("$x_2$", (SIDE * 1.2, -TALL, 0))):
        ax.annotate(name, project(*place), ha="center", va="center", fontsize=16)
    ax.set(xlim=(-1.35, 1.35), ylim=(-1.45, 1.42))
    ax.set_aspect("equal")
    ax.axis("off")


def region(ax, x: np.ndarray, y: np.ndarray, b: np.ndarray) -> None:
    """Draw the joint 95% confidence region, with both planes as points."""
    freedom = len(y) - 2 - 1  # two slopes, and the mean that was subtracted
    xtx = x.T @ x
    variance = np.sum((y - x @ b) ** 2) / freedom
    bound = 2 * variance * stats.f.ppf(0.95, 2, freedom)
    angle = np.linspace(0, 2 * np.pi, 400)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    ellipse = b[:, None] + np.sqrt(bound) * np.linalg.cholesky(np.linalg.inv(xtx)) @ circle
    ax.grid(color=GRID, linewidth=0.8)
    ax.fill(*ellipse, color=BLUE_FILL)
    ax.plot(*ellipse, color=BLUE, linewidth=2.2)
    for pair, name, color in ((b, "Best plane", BLUE), (PAIR_B, "B", VERMILLION)):
        total = np.sum((y - x @ pair) ** 2)
        ax.plot(*pair, "o", color=color, markersize=9)
        ax.annotate(f"{name}:\nsum of squares {total:.1f}", pair, xytext=(16, -2) if name == "B" else (34, -30),
                    textcoords="offset points", va="top", fontsize=13)
        print(f"  {name} {pair.round(2)}: sum of squares {total:.2f}")
    ax.set(xlim=(-3, 7.4), ylim=(-4, 4.4), xlabel="slope $b_1$", ylabel="slope $b_2$")


def main(outdir: pathlib.Path) -> None:
    fig = plt.figure(figsize=(13, 12))
    for column, r in enumerate((None, 0.0)):
        x, y = with_correlation(r)
        b = np.linalg.solve(x.T @ x, x.T @ y)
        actual = np.corrcoef(x.T)[0, 1]
        print(f"correlation {actual:.2f}: best slopes {b.round(3)}")
        top = fig.add_subplot(2, 2, 1 + column)
        space(top, x, y, b)
        name = "0" if abs(actual) < 0.005 else f"{actual:.2f}"
        top.set_title(f"Correlation between $x_1$ and $x_2$: {name}", fontsize=17)
        region(fig.add_subplot(2, 2, 3 + column), x, y, b)
    fig.tight_layout()
    path = outdir / "correlated-predictors.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
