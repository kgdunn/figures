"""Static figures for the interactive tools of the univariate-review chapter of the PID book.

Each figure shows a few states of its tool side by side, for the PDF, from the same numbers as the tool: the
random numbers come from the same generator, with the same seeds (``seeded`` and ``normal`` below are those of
``_static/js/interactive/plot.js`` in the book).

- ``bin-width.png``: 500 packages from each of two packaging lines, in bins of 80, 20 and 4 g.
- ``clt-biased-dice.png``: three dice, and the distribution of the average of 1, 2, 5 and 20 throws.
- ``qqplot-four-samples.png``: histograms and q-q plots of four samples of 50 values.
- ``confidence-levels.png``: 40 intervals for a mean at a level of 80%, 95% and 99%.

Usage
-----
    uv run --with numpy --with scipy --with matplotlib python interactive_tool_figures.py [output_dir]

Writes the four PNGs into ``output_dir`` (default: this script's own directory).
"""

from __future__ import annotations

import math
import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import norm, t

BLUE, VERMILLION, GREY = "#0072B2", "#D55E00", "#666666"

mpl.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 16, "axes.axisbelow": True})


def seeded(seed: int):
    """The repeatable random stream of the tools."""
    state = seed

    def uniform() -> float:
        nonlocal state
        state = (state * 1664525 + 1013904223) % 4294967296
        return state / 4294967296

    return uniform


def normal(uniform) -> float:
    """One standard normal value from that stream."""
    return math.sqrt(-2 * math.log(uniform() + 1e-12)) * math.cos(2 * math.pi * uniform())


def tenths(value: float) -> float:
    """One decimal, rounded as JavaScript does."""
    return math.floor(10 * value + 0.5) / 10


def packages() -> list[np.ndarray]:
    """The mass of 500 packages from line A, with one filling machine, and from line B, with two."""
    uniform = seeded(6)
    one = [tenths(1100 + 50 * normal(uniform)) for _ in range(500)]
    two = [tenths(1100 + (43 if i % 2 else -43) + 25.5 * normal(uniform)) for i in range(500)]
    return [np.array(one), np.array(two)]


def samples() -> dict[str, np.ndarray]:
    """Samples A to D of the q-q plot, sorted."""
    uniform = seeded(26470)

    def tails() -> float:
        z = normal(uniform)
        return 50 + 6 * z * math.exp(0.22 * z * z)

    draws = {
        "A": lambda: 50 + 34 * (uniform() - 0.5),
        "B": lambda: 50 + 10 * normal(uniform),
        "C": lambda: 36 + 11.5 * math.exp(0.75 * normal(uniform)),
        "D": tails,
    }
    return {name: np.sort([tenths(draw()) for _ in range(50)]) for name, draw in draws.items()}


def experiments(n: int, count: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """The average and the standard deviation of each sample; the first is that of the nine viscosities."""
    uniform = seeded(15)
    rows = [[21 + 3.5 * normal(uniform) for _ in range(30)][:n] for _ in range(count)]
    if n == 9:
        rows[0] = [23, 19, 17, 18, 24, 26, 21, 14, 18]
    return np.mean(rows, axis=1), np.std(rows, axis=1, ddof=1)


def save(fig, outdir: pathlib.Path, name: str) -> None:
    """Save with a palette of 256 colors: a third of the size."""
    path = outdir / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    with Image.open(path) as image:
        image.convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
    print(f"wrote {path}")


def bin_width(outdir: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.4), sharex=True, sharey=True, layout="constrained")
    for row, (name, mass) in zip(axes, zip("AB", packages(), strict=True), strict=True):
        print(f"line {name}: average {mass.mean():.1f} g, standard deviation {mass.std(ddof=1):.1f} g")
        for ax, width in zip(row, (80, 20, 4), strict=True):
            ax.hist(mass, bins=np.arange(880, 1321, width), density=True, color=BLUE, edgecolor="white", linewidth=0.8 if width > 4 else 0.2)
            ax.set_title(f"Line {name}, bins of {width} g")
            ax.set(xlim=(930, 1270), yticks=[0, 0.005, 0.01])
        row[0].set_ylabel("Density [per g]")
    for ax in axes[1]:
        ax.set_xlabel("Mass [g] of each package")
    save(fig, outdir, "bin-width.png")


def biased_dice(outdir: pathlib.Path) -> None:
    dice = {"Fair die": [1 / 6] * 6, "Mostly 1": [0.55, 0.2, 0.1, 0.05, 0.05, 0.05], "Only 1 and 4": [0.5, 0, 0, 0.5, 0, 0]}
    fig, axes = plt.subplots(3, 4, figsize=(14, 8.6), sharex=True, layout="constrained")
    face, grid = np.arange(1, 7), np.linspace(0.7, 6.3, 500)
    for row, (name, die) in zip(axes, dice.items(), strict=True):
        mean = face @ die
        sd = math.sqrt((face - mean) ** 2 @ die)
        for ax, n in zip(row, (1, 2, 5, 20), strict=True):
            total = np.array([1.0])
            for _ in range(n):
                total = np.convolve(total, die)
            value, apart = 1 + np.arange(len(total)) / n, 3 if name == "Only 1 and 4" else 1
            shown = total > 1e-6
            ax.bar(value[shown], total[shown], width=0.7 / n if n > 1 else 0.6, color=BLUE)
            if n > 1:
                ax.plot(grid, norm.pdf(grid, mean, sd / math.sqrt(n)) * apart / n, color="black", linewidth=1.8)
            ax.set(yticks=[], xticks=face, xlim=(0.6, 6.4))
            ax.spines["left"].set_visible(False)
            if ax in axes[0]:
                ax.set_title("One throw" if n == 1 else f"Average of {n} throws")
        row[0].set_ylabel(name)
    for ax in axes[-1]:
        ax.set_xlabel("Average")
    save(fig, outdir, "clt-biased-dice.png")


def four_samples(outdir: pathlib.Path) -> None:
    names = {"A": "A: uniform, no tails", "B": "B: normal", "C": "C: long right tail", "D": "D: two long tails"}
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.8), sharey="row", layout="constrained", height_ratios=[1, 1.7])
    for (top, bottom), (name, x) in zip(axes.T, samples().items(), strict=True):
        actual, area = (x - x.mean()) / x.std(ddof=1), (np.arange(1, 51) - 0.5) / 50
        z = norm.ppf(area)
        half = norm.ppf(0.975) / norm.pdf(z) * np.sqrt(area * (1 - area) / 50)
        outside = np.abs(actual - z) > half
        print(f"{name}: {outside.sum()} points outside the envelope")
        top.hist(actual, bins=np.arange(-4, 4.1, 0.5), color=BLUE, edgecolor="white")
        top.set_title(names[name])
        top.set(xlim=(-4, 4), yticks=[], xlabel="Standardized value")
        top.spines["left"].set_visible(False)
        bottom.fill_between(z, z - half, z + half, color=BLUE, alpha=0.13, linewidth=0)
        for side in (1, -1):
            bottom.plot(z, z + side * half, color=VERMILLION, linewidth=1.5, linestyle=(0, (5, 3)))
        bottom.plot([-4, 4], [-4, 4], color="black", linewidth=1.25)
        for which, color in ((~outside, BLUE), (outside, VERMILLION)):
            bottom.plot(z[which], actual[which], "o", color=color, markersize=6.5)
        bottom.set(xlim=(-2.6, 2.6), ylim=(-4, 4), xlabel="Theoretical quantile")
    axes[1, 0].set_ylabel("Standardized value")
    save(fig, outdir, "qqplot-four-samples.png")


def confidence_levels(outdir: pathlib.Path) -> None:
    mean, sd = experiments(9)
    fig, axes = plt.subplots(1, 3, figsize=(14, 7.6), sharex=True, sharey=True, layout="constrained")
    for ax, level in zip(axes, (80, 95, 99), strict=True):
        half = t.ppf(0.5 + level / 200, df=8) * sd / 3
        miss = np.abs(mean - 21) > half
        for row in range(40):
            color = VERMILLION if miss[row] else BLUE
            y = row if row else -1
            ax.plot([mean[row] - half[row], mean[row] + half[row]], [y, y], color=color, linewidth=2.2 if row else 5, solid_capstyle="butt")
            ax.plot(mean[row], y, "o", color=color, markersize=4 if row else 9)
        ax.axvline(21, color="black", linewidth=1.8, linestyle=(0, (5, 3)))
        ax.set_title(f"{level}%: {miss[:40].sum()} of 40 miss, {miss.sum()} of 1000")
        ax.set(xlim=(10, 32), ylim=(40, -2.2), yticks=[], xlabel="Viscosity")
        ax.spines["left"].set_visible(False)
    save(fig, outdir, "confidence-levels.png")


def main(outdir: pathlib.Path) -> None:
    for figure in (bin_width, biased_dice, four_samples, confidence_levels):
        figure(outdir)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
