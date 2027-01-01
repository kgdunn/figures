"""Solution figure for the central composite design exercise: the fitted surface and its ridge.

The twelve runs are those in ``central-composite-question.png``. The quadratic model is fitted by
least squares; the arrow follows the eigenvector whose eigenvalue is close to zero.

Usage: uv run --with matplotlib --with numpy python central-composite-question-solution.py [output folder]
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

S = np.sqrt(2)
A = np.array([-1, 1, -1, 1, 0, 0, 0, 0, 0, S, 0, -S])
B = np.array([-1, -1, 1, 1, 0, 0, 0, 0, -S, 0, S, 0])
Y = np.array([234, 252, 273, 231, 261, 258, 267, 258, 243, 243, 240, 249])
GREY, ORANGE = "0.45", "#c55a11"


def model_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One column per term: intercept, A, B, AB, AA, BB."""
    return np.stack([np.ones_like(a, dtype=float), a, b, a * b, a**2, b**2], axis=-1)


def main(out_dir: pathlib.Path) -> None:
    """Fit the model, and draw the contours, the runs and the ridge."""
    coef = np.linalg.lstsq(model_matrix(A, B), Y, rcond=None)[0]
    eigenvalues, vectors = np.linalg.eigh([[coef[4], coef[3] / 2], [coef[3] / 2, coef[5]]])
    ridge = vectors[:, np.argmin(abs(eigenvalues))]
    ridge *= -np.sign(ridge[0])  # towards low A, where the response rises
    end = 3 * ridge
    print("coefficients", coef.round(2), "eigenvalues", eigenvalues.round(2), "end", end.round(2))
    print("predicted at the centre and the end", model_matrix(np.array([0, end[0]]), np.array([0, end[1]])) @ coef)

    grid = np.linspace(-3, 3, 201)
    grid_a, grid_b = np.meshgrid(grid, grid)
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    contours = ax.contour(grid_a, grid_b, model_matrix(grid_a, grid_b) @ coef,
                          levels=[50, 100, 150, 200, 230, 250, 260, 270], colors=GREY, linewidths=1)
    ax.clabel(contours, fontsize=10, fmt="%d")
    ax.annotate("", xy=end, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 2.5, "shrinkA": 0, "shrinkB": 0})
    ax.text(-1.55, 1.62, "along the ridge", color=ORANGE, fontsize=11, rotation=-41, ha="center", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.scatter(A, B, s=42, facecolor="white", edgecolor="black", linewidth=1.6, zorder=4)
    ax.set(xlabel="A, stirrer speed [coded units]", ylabel="B, stirring time [coded units]", xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "central-composite-question-solution.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
