"""PCA figures for the tablet-spectra example in the latent variable chapter.

Five committed PNGs, replacing the base-R output of ``spectral-data.R`` and
the Python 2 script ``pharma-spectra.py``:

- ``pharma-spectra.png``: the 460 raw spectra, 650 wavelengths each.
- ``spectral-data-R2-per-variable.png``: how much of each wavelength the
  model explains, after one, two and three components.
- ``spectral-data-SPE-per-tablet.png``: the residual distance of every
  tablet from the model plane, for the same three model sizes.
- ``spectral-data-t1-t2-scoreplot.png``: the score plot with the 95% and
  99% Hotelling's T-squared ellipses, at the limits for two components.
- ``spectral-data-T2-lineplot.png``: T-squared per tablet, from three
  components, against the 95% and 99% limits for three components.

``pharma-spectra.py`` read a JCAMP-DX file from a path on a machine that no
longer exists, so the figure could not be regenerated at all. Everything
here reads ``tablet-spectra.csv`` from openmv.net, with the committed
``spectral-data.csv`` as a fallback, so a reader can reproduce all five.

The model is a PCA by singular value decomposition on the autoscaled data,
which is what ``prcomp(spectra, scale=TRUE)`` did. The T-squared limits are
computed rather than pasted in as the constants 7.90771 and 11.5244 the R
script carried. The 460 tablets are the observations the model was fitted to,
so the limits are those for fitted rows: the beta limits that
``process_improve``'s ``hotellings_t2_limit`` gives with ``judged_rows="fitted"``,
7.774 and 11.24, which the book's Hotelling's T-squared section explains.

Following the original, SPE here is the residual *distance* (the square
root of the sum of the squared residuals of a row), not the sum of squares.

Defects in the originals corrected here:

- The R² legend read "R²: 1st component", "2nd component", "3rd
  component", but the quantity plotted is cumulative: the black line is
  what one and two components explain together. The legend now says so.
- The two T-squared limits were hard-coded constants (7.90771 and
  11.5244) with no derivation, and would silently become wrong if the
  number of components or tablets changed. They are computed, and printed
  when this script runs. Those two constants were the limit
  A(N-1)/(N-A) times the F value, which treats the model's centre as known;
  the tablets are drawn against the beta limit for the observations used
  to build the model instead.
- The score plot's ellipses were drawn dotted in red and green, a pairing
  that is hard to tell apart for a colourblind reader; they are now
  distinguished by colour and dash pattern from a colourblind-safe pair.
- The three SPE panels had no limit drawn on them, so there was nothing to
  read a tablet's residual distance against, even though the neighbouring
  T-squared plot carried two limits. Each panel now shows its own 95%
  limit, computed from the SPE values for that number of components.

Usage
-----
    uv run --with 'process-improve[all]' python tablet_spectra_pca_figures.py [output_dir]
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from process_improve.multivariate.methods import hotellings_t2_limit, spe_calculation

BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#666666"
GRID = "#DDDDDD"

DPI = 300
HERE = pathlib.Path(__file__).parent
URL = "https://openmv.net/file/tablet-spectra.csv"
WAVELENGTHS = np.arange(600, 1900, 2)
COMPONENTS = (1, 2, 3)
COLOURS = {1: GREEN, 2: BLUE, 3: VERMILLION}

mpl.rcParams.update(
    {
        "font.size": 16,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 18,
        "axes.labelsize": 18,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 15,
        "axes.axisbelow": True,
    }
)


def save(fig, outdir: pathlib.Path, name: str) -> None:
    fig.savefig(outdir / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {outdir / name}")


def spectra() -> np.ndarray:
    """The 460 by 650 matrix of absorbances."""
    try:
        data = pd.read_csv(URL, header=None, index_col=0)
    except Exception:  # noqa: BLE001 - the committed copy is the fallback
        data = pd.read_csv(HERE / "spectral-data.csv", header=None)
    return data.to_numpy(dtype=float)


def autoscale(data: np.ndarray) -> np.ndarray:
    return (data - data.mean(axis=0)) / data.std(axis=0, ddof=1)


def principal_components(scaled: np.ndarray):
    left, singular_values, right = np.linalg.svd(scaled, full_matrices=False)
    scores = left * singular_values
    loadings = right.T
    explained = singular_values**2 / np.sum(singular_values**2)
    # prcomp reports the standard deviation of each score.
    spread = singular_values / np.sqrt(len(scaled) - 1)
    return scores, loadings, explained, spread


def raw_spectra_plot(data: np.ndarray, outdir: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.grid(color=GRID, linewidth=0.8)
    # 460 overlaid curves: a single translucent colour shows the shared
    # shape and the spread around it better than 460 distinct hues.
    ax.plot(WAVELENGTHS, data.T, color=BLUE, linewidth=0.5, alpha=0.25)
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel("Absorbance")
    ax.set_xlim(WAVELENGTHS[0], WAVELENGTHS[-1])
    ax.annotate(f"{len(data)} tablets, {data.shape[1]} wavelengths each",
                (0.985, 0.95), xycoords="axes fraction", ha="right", va="top",
                fontsize=15, color=GREY)
    save(fig, outdir, "pharma-spectra.png")


def reconstruction(scaled: np.ndarray, scores: np.ndarray, loadings: np.ndarray, a: int):
    """Fitted values, residual distance per row, and cumulative R² per column."""
    fitted = scores[:, :a] @ loadings[:, :a].T
    residuals = scaled - fitted
    distance = np.sqrt((residuals**2).sum(axis=1))
    r2_per_column = (fitted**2).sum(axis=0) / (scaled**2).sum(axis=0)
    return distance, r2_per_column


def r2_per_wavelength(r2: dict, outdir: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.grid(color=GRID, linewidth=0.8)
    for a in COMPONENTS:
        ax.plot(WAVELENGTHS, r2[a], color=COLOURS[a], linewidth=1 + a,
                label=f"Cumulative $R^2$ after {a} component" + ("s" if a > 1 else ""))
    ax.set_ylim(0, 1.02)
    ax.set_xlim(WAVELENGTHS[0], WAVELENGTHS[-1])
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel("$R^2$ per wavelength")
    ax.legend(loc="lower left", frameon=False)
    save(fig, outdir, "spectral-data-R2-per-variable.png")


def spe_per_tablet(spe: dict, outdir: pathlib.Path) -> None:
    tablets = np.arange(1, len(spe[1]) + 1)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ax, a in zip(axes, COMPONENTS):
        limit = float(spe_calculation(spe[a], conf_level=0.95))
        above = int((spe[a] > limit).sum())
        print(f"A = {a}: 95% SPE limit {limit:.2f}, {above} of {len(tablets)} tablets above it")
        ax.grid(color=GRID, linewidth=0.8)
        ax.plot(tablets, spe[a], color=COLOURS[a], linewidth=1.0)
        ax.axhline(limit, color=GREY, linestyle="--", linewidth=1.6)
        ax.annotate(f"95% limit = {limit:.1f}", (2, limit),
                    xytext=(0, 5), textcoords="offset points", ha="left",
                    va="bottom", color=GREY, fontsize=14)
        ax.set_ylabel(f"SPE: A = {a}")
        ax.set_ylim(0, spe[1].max() * 1.05)
    axes[-1].set_xlabel("Tablet number")
    axes[-1].set_xlim(0, len(tablets) + 1)
    fig.tight_layout()
    save(fig, outdir, "spectral-data-SPE-per-tablet.png")


def t2_limit(n_rows: int, n_components: int, confidence: float) -> float:
    """Hotelling's T-squared limit for observations used to build the model.

    These 460 tablets are the fitting set, so the limit is the one for fitted
    rows: ``(N-1)^2/N`` times the beta percentile, which is what
    ``process_improve``'s ``hotellings_t2_limit`` gives with
    ``judged_rows="fitted"``. A future observation, not in the fit, would use
    the wider F limit, ``judged_rows="new"``.
    """
    return float(hotellings_t2_limit(conf_level=confidence, n_components=n_components,
                                     n_rows=n_rows, judged_rows="fitted"))


def ellipse(spread_i: float, spread_j: float, limit: float) -> np.ndarray:
    angle = np.linspace(0, 2 * np.pi, 200)
    return np.column_stack([
        np.sqrt(limit) * spread_i * np.cos(angle),
        np.sqrt(limit) * spread_j * np.sin(angle),
    ])


def score_plot(scores: np.ndarray, spread: np.ndarray, explained: np.ndarray, limits: dict,
               outdir: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.grid(color=GRID, linewidth=0.8)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.axvline(0, color="black", linewidth=1.0)
    ax.plot(scores[:, 0], scores[:, 1], "o", markersize=6, markerfacecolor="none",
            markeredgecolor=BLUE, markeredgewidth=1.2)
    for confidence, style in ((0.95, "--"), (0.99, "-")):
        curve = ellipse(spread[0], spread[1], limits[confidence])
        ax.plot(curve[:, 0], curve[:, 1], style,
                color=ORANGE if confidence == 0.95 else VERMILLION,
                linewidth=2, label=f"{100 * confidence:.0f}% limit")
    ax.set_xlabel(f"$t_1$ [{explained[0]:.1%}]")
    ax.set_ylabel(f"$t_2$ [{explained[1]:.1%}]")
    ax.set_title("Score plot for tablet spectra")
    # Lower left: the one corner with no tablet in it.
    ax.legend(frameon=False, loc="lower left")
    save(fig, outdir, "spectral-data-t1-t2-scoreplot.png")


def t2_line_plot(t2: np.ndarray, limits: dict, outdir: pathlib.Path) -> None:
    tablets = np.arange(1, len(t2) + 1)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.grid(color=GRID, linewidth=0.8)
    ax.plot(tablets, t2, color=BLUE, linewidth=1.0)
    for confidence, colour, style in ((0.95, ORANGE, "--"), (0.99, VERMILLION, "-")):
        ax.axhline(limits[confidence], color=colour, linestyle=style, linewidth=2)
        ax.annotate(f"{100 * confidence:.0f}% limit", (2, limits[confidence]),
                    xytext=(0, 6), textcoords="offset points", color=colour,
                    fontsize=15, va="bottom")
    ax.set_xlabel("Tablet order")
    ax.set_ylabel("Hotelling's $T^2$")
    ax.set_xlim(0, len(t2) + 1)
    ax.set_ylim(0, max(t2.max(), limits[0.99]) * 1.08)
    save(fig, outdir, "spectral-data-T2-lineplot.png")


def main(outdir: pathlib.Path) -> None:
    data = spectra()
    scaled = autoscale(data)
    scores, loadings, explained, spread = principal_components(scaled)
    n_rows = len(data)

    print(f"{n_rows} tablets, {data.shape[1]} wavelengths")
    print("standard deviation per component: "
          + ", ".join(f"{v:.4f}" for v in spread[:4]))
    print("proportion of variance:           "
          + ", ".join(f"{v:.4f}" for v in explained[:4]))
    print("cumulative proportion:            "
          + ", ".join(f"{v:.4f}" for v in np.cumsum(explained[:4])))

    spe, r2 = {}, {}
    for a in COMPONENTS:
        spe[a], r2[a] = reconstruction(scaled, scores, loadings, a)
        print(f"A = {a}: largest SPE {spe[a].max():.2f}, "
              f"R² over all wavelengths {r2[a].mean():.4f}")

    limits = {c: t2_limit(n_rows, 3, c) for c in (0.95, 0.99)}
    print(f"T² limits with 3 components: 95% {limits[0.95]:.5f}, 99% {limits[0.99]:.5f}")
    t2 = ((scores[:, :3] / spread[:3]) ** 2).sum(axis=1)
    print(f"tablets above the 95% limit: {int((t2 > limits[0.95]).sum())}; "
          f"above the 99% limit: {int((t2 > limits[0.99]).sum())}")

    raw_spectra_plot(data, outdir)
    r2_per_wavelength(r2, outdir)
    spe_per_tablet(spe, outdir)
    # The score plot shows two scores, so its ellipses take the limits for two
    # components; the line plot above them is T-squared for all three.
    ellipse_limits = {c: t2_limit(n_rows, 2, c) for c in (0.95, 0.99)}
    print(f"T² limits with 2 components: 95% {ellipse_limits[0.95]:.3f}, 99% {ellipse_limits[0.99]:.3f}")
    t2_two = ((scores[:, :2] / spread[:2]) ** 2).sum(axis=1)
    print(f"tablets outside the 95% ellipse: {int((t2_two > ellipse_limits[0.95]).sum())}")
    score_plot(scores, spread, explained, ellipse_limits, outdir)
    t2_line_plot(t2, limits, outdir)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
