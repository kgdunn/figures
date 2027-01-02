"""
Two cubes for the section on half fractions: the eight runs of the three-factor example (pollutant, lb per day), and the
four of them where S = CT. The coefficient of T is 0.75 from all eight, and -6.00 from the four, because T is then an
alias of the interaction C x S, whose coefficient is -6.75.

The interactive tool `half-fraction` of the HTML edition (kgdunn/pid-book) shows the same runs and the same sums.

    python half-fraction-three-factor-example.py
"""

import itertools
import pathlib

import matplotlib.pyplot as plt
import numpy as np

BLUE, VERMILLION, GRAY = "#0072B2", "#D55E00", "#8a8a8a"
POLLUTANT = dict(zip([(c, t, s) for s, t, c in itertools.product((-1, 1), repeat=3)], [5, 30, 6, 33, 4, 3, 5, 4], strict=True))


def place(c: float, t: float, s: float) -> np.ndarray:
    """The corner on paper: C to the right, T to the back, S up."""
    return np.array([c + 0.62 * t, s + 0.42 * t])


def cube(ax: plt.Axes, runs: list[tuple[int, int, int]], title: str) -> None:
    for corner in POLLUTANT:
        for k in range(3):
            if corner[k] < 0:
                other = tuple(1 if i == k else v for i, v in enumerate(corner))
                ax.plot(*np.array([place(*corner), place(*other)]).T, color=GRAY, linewidth=1.2, zorder=1)
    for corner, y in POLLUTANT.items():
        ran, (px, py) = corner in runs, place(*corner)
        color = BLUE if corner[1] > 0 else VERMILLION
        ax.plot(px, py, "o", markersize=15, color=color if ran else "white", markeredgecolor=color if ran else GRAY, markeredgewidth=1.5, zorder=2)
        left = corner[0] < 0
        ax.annotate(str(y), (px, py), xytext=(-14 if left else 14, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=17, color="black" if ran else GRAY)
    high, low = ([POLLUTANT[r] for r in runs if r[1] == level] for level in (1, -1))
    estimate = (sum(high) - sum(low)) / len(runs)
    print(f"{title}: T = {estimate:.2f}")
    ax.set_title(title, fontsize=18, pad=10)
    total = f"({' + '.join(map(str, high))} − {' − '.join(map(str, low))}) / {len(runs)}"
    ax.text(0, -2.15, f"Coefficient of T = {total} = {estimate:.2f}".replace("-", "−"), ha="center", fontsize=15)
    ax.text(*(place(0, -1, -1) + [0, -0.3]), "C", ha="center", fontsize=17)
    ax.text(*(place(1, 0, -1) + [0.14, -0.2]), "T", ha="left", fontsize=17)
    ax.text(*(place(-1, -1, 0) + [-0.14, 0]), "S", ha="right", va="center", fontsize=17)
    ax.set(xlim=(-2.25, 2.25), ylim=(-2.3, 1.9), aspect="equal")
    ax.axis("off")


if __name__ == "__main__":
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9), layout="constrained")
    cube(axes[0], list(POLLUTANT), "All 8 runs")
    cube(axes[1], [r for r in POLLUTANT if r[2] == r[0] * r[1]], "4 runs, where S = CT")
    fig.savefig(pathlib.Path(__file__).with_suffix(".png"), dpi=150, bbox_inches="tight")
