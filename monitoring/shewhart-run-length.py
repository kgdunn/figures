"""A Shewhart chart that waits for its signal, and the distribution that each new subgroup mean comes from.

For the section of the PID book on the average run length. Ten subgroups of n = 4 are on target, and then
the mean shifts by one sigma. The distribution after the shift lies on its side on the same axis: its blue
part is beta, the chance that a subgroup mean still lies inside the limits. The interactive version is in
the book (``_static/js/interactive/shewhart.js``).

Usage
-----
    uv run --with numpy --with scipy --with matplotlib python shewhart-run-length.py [output_dir]

Writes ``shewhart-run-length.png`` into ``output_dir`` (default: this script's own directory). The data
are seeded; the seed is one whose run length, 6, is the average run length of this shift.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import norm

BLUE, VERMILLION, PINK, GREY = "#0072B2", "#D55E00", "#C2188A", "#666666"
N, SHIFT, START = 4, 1.0, 10
SE = 1 / np.sqrt(N)  # of a subgroup mean, in units of sigma
LIMIT = 3 * SE

mpl.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 17, "axes.axisbelow": True})


def run(seed: int) -> np.ndarray:
    """Subgroup means on target, and then shifted up to the first one outside the limits."""
    rng = np.random.default_rng(seed)
    means = list(rng.normal(0, SE, START))
    while len(means) == START or abs(means[-1]) <= LIMIT:
        means.append(rng.normal(SHIFT, SE))
    return np.array(means)


def main(outdir: pathlib.Path) -> None:
    beta = norm.cdf(LIMIT, SHIFT, SE) - norm.cdf(-LIMIT, SHIFT, SE)
    average = 1 / (1 - beta)
    seed = next(s for s in range(200) if len(run(s)) == START + round(average) and np.abs(run(s)[:START]).max() < 2 * SE)
    means = run(seed)
    print(f"beta {beta:.4f}, average run length {average:.1f}, seed {seed}: signal after {len(means) - START}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True, width_ratios=[3, 1.15], layout="constrained")
    x = np.arange(1, len(means) + 1)
    left.axhspan(-LIMIT, LIMIT, color=BLUE, alpha=0.1, linewidth=0)
    for limit, name in ((LIMIT, "UCL"), (-LIMIT, "LCL")):
        for ax in (left, right):
            ax.axhline(limit, color="black", linewidth=1.5, linestyle=(0, (5, 3)))
        left.annotate(name, (0.4, limit), xytext=(0, 6 if limit > 0 else -18), textcoords="offset points")
    left.axhline(0, color=GREY, linewidth=1)
    left.axvline(START + 0.5, color=PINK, linewidth=1.8, linestyle=":")
    left.plot([0.2, START + 0.5, START + 0.5, len(means) + 1.2], [0, 0, SHIFT, SHIFT], color=PINK, linewidth=2.5)
    left.annotate(f"the mean shifts by {SHIFT:.0f}σ", (START + 0.5, -2.05), xytext=(7, 0), textcoords="offset points", color=PINK)
    left.plot(x, means, color=BLUE, linewidth=1.5)
    left.plot(x[:-1], means[:-1], "o", color=BLUE, markersize=9)
    left.plot(x[-1], means[-1], "o", color=VERMILLION, markersize=13)
    left.annotate(f"signal detected\nafter {len(means) - START} subgroups", (x[-1], means[-1]), xytext=(-14, 6), textcoords="offset points", ha="right", va="center", color=VERMILLION)
    left.set(xlim=(0.2, len(means) + 1.2), ylim=(-2.3, 3.1), xticks=range(2, len(means) + 1, 2), xlabel="Subgroup", ylabel="Subgroup mean, in units of σ from the target")

    y = np.linspace(-2.3, 3.1, 600)
    after = norm.pdf(y, SHIFT, SE)
    inside = np.abs(y) <= LIMIT
    right.fill_betweenx(y, 0, np.where(inside, after, 0), color=BLUE, alpha=0.35, linewidth=0)
    right.fill_betweenx(y[y > LIMIT], 0, after[y > LIMIT], color=VERMILLION, alpha=0.8, linewidth=0)
    right.plot(after, y, color="black", linewidth=2)
    right.plot(norm.pdf(y, 0, SE), y, color=GREY, linewidth=1.5, linestyle=(0, (4, 3)))
    right.annotate(f"$\\beta$ = {beta:.4f}", (0.2, 1.05), fontsize=17)
    right.annotate(f"$1 - \\beta$ = {1 - beta:.4f}", (0.28, 1.95), fontsize=16, color=VERMILLION)
    right.annotate("before\nthe shift", (0.62, -0.62), color=GREY, va="top")
    right.annotate(f"ARL$_1$ = 1 / (1 - $\\beta$) = {average:.1f}", (0.06, 2.78), fontsize=16)
    right.set(xlim=(0, 1.02), xticks=[], xlabel="Distribution of the means")
    path = outdir / "shewhart-run-length.png"
    fig.savefig(path, dpi=150)
    with Image.open(path) as image:  # 256 colours: a third of the size
        image.convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
