"""Three monitoring charts of one autocorrelated process that does not change, for the PID book.

The series is simulated, so the process is known to be unchanged and every alarm is a false one.
Each deviation from the mean of 20 is 0.9 of the deviation before it, plus a random shock; the
standard deviation of the series is 3.

- Top: means of subgroups of 5, with limits from the standard deviations inside the subgroups.
- Middle: the EWMA with lambda = 0.1, with its usual limits.
- Bottom: the errors of the EWMA as a forecast of the next value, with limits at three times
  their own standard deviation. Lambda is the value that gives the smallest errors.

The limits and lambda come from all 20 000 simulated values; the figure draws the first 300.
The EWMA page shows the equivalent Plotly code, with the same seed; the committed figure is this
matplotlib rendering.

Usage
-----
    uv run --with numpy --with scipy --with matplotlib --with pillow python autocorrelated-data.py [output_dir]

Writes ``autocorrelated-data.png`` into ``output_dir`` (default: this script's own directory).
"""

from __future__ import annotations

import argparse
import io
import pathlib

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.special import gamma

MU, SIGMA, PHI, N_SAMPLES, SEED = 20, 3, 0.9, 20_000, 1  # as in the book's code
SHOWN = 300
VERMILLION = "#D55E00"
INK = "#222222"
GRID = "#E3E3E3"
DPI = 160
HERE = pathlib.Path(__file__).parent

mpl.rcParams.update(
    {
        # The book shows this figure about 650 pixels (6.5 inches) wide, so the text is sized for that.
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.edgecolor": "0.4",
        "xtick.color": "0.4",
        "ytick.color": "0.4",
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
    }
)


def autocorrelated(phi: float, n: int, seed: int) -> np.ndarray:
    """Values whose deviation from the mean is a fraction phi of the one before it, plus a shock."""
    shocks = np.random.default_rng(seed).normal(0, SIGMA * np.sqrt(1 - phi**2), n)
    y = np.full(n, float(MU))
    for t in range(1, n):
        y[t] = MU + phi * (y[t - 1] - MU) + shocks[t]
    return y


def ewma(y: np.ndarray, lam: float) -> np.ndarray:
    """The EWMA of y, started at the mean."""
    smooth, previous = np.zeros(len(y)), float(MU)
    for t, value in enumerate(y):
        previous = smooth[t] = lam * value + (1 - lam) * previous
    return smooth


def subgroup_chart(y: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    """The means of subgroups of n values, and the half-width of their usual limits."""
    groups = y.reshape(-1, n)
    a_n = np.sqrt(2) * gamma(n / 2) / (np.sqrt(n - 1) * gamma((n - 1) / 2))
    return groups.mean(axis=1), 3 * groups.std(axis=1, ddof=1).mean() / (a_n * np.sqrt(n))


def save(fig, outdir: pathlib.Path, name: str) -> None:
    """Write the figure as a PNG with a palette of 64 colours: the same image in a smaller file."""
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=DPI)
    plt.close(fig)
    image = Image.open(buffer).convert("RGB").quantize(64, dither=Image.Dither.NONE)
    image.save(outdir / name, optimize=True)
    print(f"wrote {outdir / name}")


def main(outdir: pathlib.Path) -> None:
    y = autocorrelated(PHI, N_SAMPLES, SEED)
    means, means_half = subgroup_chart(y, 5)
    lam = 0.1
    errors = {k: y[1:] - ewma(y, k)[:-1] for k in np.linspace(0.1, 1, 10)}
    best = min(errors, key=lambda k: np.mean(errors[k] ** 2))

    # Title, axis name, the sample number of each point, the points, their centre, half-width of the limits.
    charts = [
        (
            "Means of subgroups of 5, usual limits",
            "Subgroup mean",
            np.arange(5, N_SAMPLES + 1, 5),
            means,
            MU,
            means_half,
        ),
        (
            "EWMA with \u03bb = 0.1, usual limits",
            "EWMA",
            np.arange(1, N_SAMPLES + 1),
            ewma(y, lam),
            MU,
            3 * SIGMA * np.sqrt(lam / (2 - lam)),
        ),
        (
            f"Prediction errors of the EWMA with \u03bb = {best:.1f}",
            "Error",
            np.arange(2, N_SAMPLES + 1),
            errors[best],
            0,
            3 * errors[best].std(),
        ),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True, layout="constrained")
    for ax, (title, name, sample, value, centre, half) in zip(axes, charts, strict=True):
        outside = np.abs(value - centre) > half
        shown = sample <= SHOWN
        print(f"{title}: {outside.mean():.1%} of all points, {outside[shown].sum()} of the {shown.sum()} drawn")
        ax.axhspan(centre - half, centre + half, color="0.94", linewidth=0, zorder=0)
        for limit in (centre - half, centre + half):
            ax.axhline(limit, color="0.35", linewidth=1, linestyle="--", zorder=2)
        ax.plot(sample[shown], value[shown], color="0.25", linewidth=1, marker="o", markersize=2.6, zorder=3)
        ax.plot(
            sample[shown & outside],
            value[shown & outside],
            linestyle="none",
            marker="o",
            markersize=5,
            color=VERMILLION,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=4,
        )
        ax.set_title(title, loc="left")
        ax.set_ylabel(name)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_xlim(0, SHOWN + 2)
    axes[-1].set_xlabel("Sample")
    save(fig, outdir, "autocorrelated-data.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", nargs="?", type=pathlib.Path, default=HERE)
    main(parser.parse_args().output_dir)
