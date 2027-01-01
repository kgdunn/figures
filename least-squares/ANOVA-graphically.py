"""The distance from one observation to the mean, split by the least squares line into two parts.

Redraws ``ANOVA-graphically.png`` with the distances as labels. The earlier version, drawn by hand in
``ANOVA-graphically.svg``, labelled them TSS, RegSS and RSS, which are sums of squares over all observations.

Usage: uv run --with matplotlib python ANOVA-graphically.py [output folder]
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SLOPE, X_MEAN, Y_MEAN = 0.64, 3.4, 1.55
X_I, Y_I = 5.2, 4.3
BLUE = "#1f3d7a"


def main(out_dir: pathlib.Path) -> None:
    """Draw the line, the observation and the three distances."""
    plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
    y_hat = Y_MEAN + SLOPE * (X_I - X_MEAN)
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    ax.axis("off")
    ax.set(xlim=(-0.8, 7.4), ylim=(-1.2, 5.6))
    for tip in ((7.1, 0), (0, 5.3)):
        start = (-0.3, 0) if tip[1] == 0 else (0, -1.1)
        ax.annotate("", xy=tip, xytext=start, arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 2, "mutation_scale": 22})
    ax.text(7.25, 0, "$x$", fontsize=24, va="center")
    ax.text(0, 5.42, "$y$", fontsize=24, ha="center")
    ax.plot([-0.3, 6.2], [Y_MEAN + SLOPE * (x - X_MEAN) for x in (-0.3, 6.2)], color="black", lw=1.4)
    for height, label in ((Y_I, "$y_i$"), (y_hat, r"$\hat{y}_i$"), (Y_MEAN, r"$\overline{y}$")):
        ax.plot([-0.3, 6.1], [height, height], color="black", lw=1.6, ls=(0, (1, 4)))
        ax.text(-0.4, height, label, fontsize=24, ha="right", va="center")
    ax.plot([X_MEAN, X_MEAN], [-0.15, Y_MEAN], color="black", lw=1.6, ls=(0, (1, 4)))
    ax.text(X_MEAN, -0.25, r"$\overline{x}$", fontsize=24, ha="center", va="top")
    for x, low, high, label, side in (
        (2.0, Y_MEAN, Y_I, r"$y_i - \overline{y}$", "left"),
        (X_I, Y_MEAN, y_hat, r"$\hat{y}_i - \overline{y}$", "right"),
        (X_I, y_hat, Y_I, r"$y_i - \hat{y}_i$", "right"),
    ):
        ax.annotate("", xy=(x, high), xytext=(x, low), arrowprops={"arrowstyle": "<|-|>", "color": "black", "lw": 1.6, "mutation_scale": 16, "shrinkA": 0, "shrinkB": 0})
        ax.text(x + (-0.12 if side == "left" else 0.12), low + 0.6 * (high - low), label, fontsize=22, va="center", ha="right" if side == "left" else "left",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=3)
    ax.scatter([X_I], [Y_I], s=170, facecolor="white", edgecolor=BLUE, linewidth=3, zorder=4)
    ax.text(X_I, Y_I + 0.28, "$(x_i, y_i)$", fontsize=22, ha="center")
    fig.tight_layout(pad=0.2)
    fig.savefig(out_dir / "ANOVA-graphically.png", dpi=220, facecolor="white")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
