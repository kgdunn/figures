"""
Two cubes for the section on half fractions, which stand as its cube of A, B and C: all eight runs, and the four where
C = AB. The coefficient of A is 0.75 from all eight, and -6.00 from the four, because A is then an alias of the
interaction BC, whose coefficient is -6.75. The results are those of the three-factor example of the chapter, with its
temperature as A, its chemical as B and its stirring speed as C.

The interactive tool `half-fraction` of the HTML edition (kgdunn/pid-book) shows the same runs and the same sums.

    python half-fraction-confounding.py
"""

import itertools
import pathlib

import matplotlib.pyplot as plt
import numpy as np

BLUE, VERMILLION, GRAY = "#0072B2", "#D55E00", "#8a8a8a"
RESULTS = dict(zip([(a, b, c) for c, b, a in itertools.product((-1, 1), repeat=3)], [5, 6, 30, 33, 4, 5, 3, 4], strict=True))


def place(a: float, b: float, c: float) -> np.ndarray:
    """The corner on paper: A to the right, B up, C to the back."""
    return np.array([a + 0.62 * c, b + 0.42 * c])


def cube(ax: plt.Axes, runs: list[tuple[int, int, int]], title: str) -> None:
    for corner in RESULTS:
        for k in range(3):
            if corner[k] < 0:
                other = tuple(1 if i == k else v for i, v in enumerate(corner))
                ax.plot(*np.array([place(*corner), place(*other)]).T, color=GRAY, linewidth=1.2, zorder=1)
    for corner, y in RESULTS.items():
        ran, (px, py) = corner in runs, place(*corner)
        color = BLUE if corner[0] > 0 else VERMILLION
        ax.plot(px, py, "o", markersize=15 if ran else 7, color=color if ran else GRAY, zorder=2)
        left = corner[0] < 0
        ax.annotate(str(y), (px, py), xytext=(-14 if left else 14, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=17, color="black" if ran else GRAY)
    high, low = ([RESULTS[r] for r in runs if r[0] == level] for level in (1, -1))
    estimate = (sum(high) - sum(low)) / len(runs)
    print(f"{title}: A = {estimate:.2f}")
    ax.set_title(title, fontsize=18, pad=10)
    total = f"({' + '.join(map(str, high))} − {' − '.join(map(str, low))}) / {len(runs)}"
    ax.text(0, -2.15, f"Coefficient of A = {total} = {estimate:.2f}".replace("-", "−"), ha="center", fontsize=15)
    ax.text(*(place(0, -1, -1) + [0, -0.3]), "A", ha="center", fontsize=17, fontweight="bold")
    ax.text(*(place(1, -1, 0) + [0.14, -0.2]), "C", ha="left", fontsize=17, fontweight="bold")
    ax.text(*(place(-1, 0, -1) + [-0.14, 0]), "B", ha="right", va="center", fontsize=17, fontweight="bold")
    ax.set(xlim=(-2.25, 2.25), ylim=(-2.3, 1.9), aspect="equal")
    ax.axis("off")


if __name__ == "__main__":
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9), layout="constrained")
    cube(axes[0], list(RESULTS), "All 8 runs")
    cube(axes[1], [r for r in RESULTS if r[2] == r[0] * r[1]], "4 runs, where C = AB")
    fig.savefig(pathlib.Path(__file__).with_suffix(".png"), dpi=150, bbox_inches="tight")
