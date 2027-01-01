"""Room-temperature figures for the latent variable chapter.

Six committed PNGs, five of them replacing the base-R output of ``temperature-data.R``,
the lattice cube it drew, the empty cube of ``3d-example.R``,
``room-temperature-plots.py``, and the Python 2 scripts that pasted panels
together (``temperature-data-combine.py``,
``room-temperature-plots-combine.py``):

- ``room-temperature-plots.png``: the four thermometers over three days,
  one panel each, which the chapter asks the reader to explain.
- ``temperature-2d-and-3d-plot.png``: two of the thermometers against each
  other, and three of them as a data swarm, side by side.
- ``temperatures-first-loading.png``: the first loading vector, which
  spreads its weight evenly over four correlated variables.
- ``temperatures-SPE-after-one-PC.png``: the squared prediction error of
  each observation against a one-component model, with a 95% limit.
- ``temperatures-SPE-contributions.png``: the SPE contributions of observation
  51, which has the largest SPE, beside the raw temperatures around it.
- ``3d-example-empty.png``: an empty box with the two scores on its base
  and the SPE as its height. An exercise asks the reader to describe the
  plot that belongs in it, so it holds no data.

All but the empty box are computed from the published dataset rather than regenerated
from a random seed, which is what ``room-temperature-plots.py`` did, so the
figures and the reader's own download agree.

The PCA is on autoscaled data by singular value decomposition, which is
what ``prcomp(temps, scale=TRUE)`` did.

The SPE is the square root of the sum of the squared residuals, as the chapter
defines it, and its 95% limit is the one the chapter describes and that
``spe_limit`` in ``process_improve`` returns: a scaled chi-squared
distribution fitted to the squared SPE values of all the observations.

Defects in the originals corrected here:

- The loading bar plot ran from -0.7 to +0.7 with no zero line and four
  identical bars, which made a figure about "the weights are spread
  evenly" hard to read. The four values are printed and the bars labelled.
- The two 2D and 3D panels were pasted together by a script that needed a
  ``transparent-pixel.png`` spacer file. They are drawn as one figure.
- The 2D panel was labelled "Front left" against "Back left" while plotting
  the second column of a frame built as front left, front right, back left.
  It plotted front left against front right. The axis labels now match the
  data.

Usage
-----
    uv run --with numpy --with pandas --with scipy --with matplotlib python room_temperature_pca_figures.py [output_dir]
"""

from __future__ import annotations

import itertools
import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BLUE = "#0072B2"
BLUE_FILL = "#B3D4EA"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
GREEN = "#009E73"
GREY = "#666666"
GRID = "#DDDDDD"

DPI = 300
HERE = pathlib.Path(__file__).parent
URL = "https://openmv.net/file/room-temperature.csv"
CORNERS = ["FrontLeft", "FrontRight", "BackLeft", "BackRight"]
PRETTY = {"FrontLeft": "Front left", "FrontRight": "Front right",
          "BackLeft": "Back left", "BackRight": "Back right"}
# Readings are half-hourly over three days.
PER_DAY = 48

mpl.rcParams.update(
    {
        "font.size": 16,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 18,
        "axes.labelsize": 17,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 15,
        "axes.axisbelow": True,
    }
)


def save(fig, outdir: pathlib.Path, name: str, dpi: int = DPI) -> None:
    fig.savefig(outdir / name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {outdir / name}")


def temperatures() -> pd.DataFrame:
    try:
        data = pd.read_csv(URL)
    except Exception:  # noqa: BLE001 - the committed copy is the fallback
        data = pd.read_csv(HERE / "room-temperature.csv")
    return data[CORNERS]


def autoscale(data: pd.DataFrame) -> pd.DataFrame:
    return (data - data.mean()) / data.std(ddof=1)


def principal_components(scaled: pd.DataFrame):
    left, singular_values, right = np.linalg.svd(scaled.to_numpy(), full_matrices=False)
    loadings = right.T
    scores = left * singular_values
    if loadings[0, 0] < 0:
        loadings[:, 0] *= -1
        scores[:, 0] *= -1
    explained = singular_values**2 / np.sum(singular_values**2)
    return scores, loadings, explained


def sequence_plots(data: pd.DataFrame, outdir: pathlib.Path) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True, sharey=True)
    for ax, corner in zip(axes, CORNERS):
        ax.grid(color=GRID, linewidth=0.8)
        ax.plot(np.arange(1, len(data) + 1), data[corner], color=BLUE, linewidth=1.6)
        ax.set_ylabel("K", rotation=0, labelpad=14)
        ax.annotate(PRETTY[corner], (0.012, 0.08), xycoords="axes fraction",
                    fontsize=16, color=BLUE)
        for boundary in range(PER_DAY, len(data), PER_DAY):
            ax.axvline(boundary, color=GREY, linewidth=1.0, linestyle=":")
    axes[0].set_title("Temperature of a room, measured at the 4 corners")
    axes[-1].set_xlabel("Sequence order (half-hourly readings over 3 days)")
    axes[-1].set_xlim(0, len(data) + 1)
    fig.tight_layout()
    save(fig, outdir, "room-temperature-plots.png")


def two_and_three_dimensions(data: pd.DataFrame, outdir: pathlib.Path) -> None:
    fig = plt.figure(figsize=(15, 7))

    ax = fig.add_subplot(1, 2, 1)
    ax.grid(color=GRID, linewidth=0.8)
    # The original plotted front left against front right, and labelled the
    # y-axis "Back left". Correcting the label rather than the variable: the
    # surrounding prose asks the reader to see one definite trend and
    # summarise it with a line, and these two thermometers sit on the same
    # side of the room, so they track each other closely (r = 0.85). Front
    # left against back left is opposite corners, r = 0.56, with a separate
    # group of about thirty observations where the back ran cool; that is a
    # real feature of the data, but it is not what this figure is for. The
    # two variables here are also the first two of the three in the panel
    # beside it, so the pair reads as a step towards it.
    ax.plot(data["FrontLeft"], data["FrontRight"], "o", markersize=8, color=BLUE)
    ax.set_xlabel("Front left temperatures [K]")
    ax.set_ylabel("Front right temperatures [K]")
    ax.set_title("K = 2 variables", fontsize=17)

    ax = fig.add_subplot(1, 2, 2, projection="3d")
    ax.scatter(data["FrontLeft"], data["FrontRight"], data["BackLeft"],
               s=26, color=BLUE, depthshade=False)
    ax.set_xlabel("Front left", labelpad=12)
    ax.set_ylabel("Front right", labelpad=12)
    ax.set_zlabel("Back left", labelpad=10)
    ax.set_title("K = 3 variables", fontsize=17)
    ax.view_init(elev=18, azim=-60)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(mpl.ticker.MaxNLocator(4))
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor(GRID)
        axis._axinfo["grid"]["color"] = GRID
    fig.tight_layout()
    save(fig, outdir, "temperature-2d-and-3d-plot.png")


def first_loading(loadings: np.ndarray, outdir: pathlib.Path) -> None:
    values = loadings[:, 0]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.bar([PRETTY[c] for c in CORNERS], values, color=BLUE_FILL, edgecolor=BLUE,
           linewidth=1.6, width=0.6)
    for position, value in enumerate(values):
        ax.annotate(f"{value:+.3f}", (position, value), ha="center",
                    va="bottom" if value > 0 else "top",
                    xytext=(0, 6 if value > 0 else -6), textcoords="offset points",
                    fontsize=15)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_ylim(-0.7, 0.7)
    ax.set_ylabel("Loadings: component 1")
    save(fig, outdir, "temperatures-first-loading.png")


def spe_plot(scaled: pd.DataFrame, scores: np.ndarray, loadings: np.ndarray,
             outdir: pathlib.Path) -> None:
    residuals = scaled.to_numpy() - np.outer(scores[:, 0], loadings[:, 0])
    squared = (residuals**2).sum(axis=1)
    spe = np.sqrt(squared)
    mean, variance = squared.mean(), squared.var(ddof=1)
    scale, freedom = variance / (2 * mean), 2 * mean**2 / variance
    limit = float(np.sqrt(scale * stats.chi2.ppf(0.95, freedom)))
    above = np.flatnonzero(spe > limit) + 1
    print(f"SPE after 1 component: 95% limit = {limit:.3f}")
    print(f"observations above the limit: {', '.join(str(i) for i in above)}")
    print(f"largest SPE = {spe.max():.2f} at observation {spe.argmax() + 1}")

    order = np.arange(1, len(spe) + 1)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.grid(color=GRID, linewidth=0.8)
    ax.plot(order, spe, "-", color=GREY, linewidth=1.0)
    ax.plot(order, spe, "o", markersize=6, markerfacecolor="white",
            markeredgecolor=BLUE, markeredgewidth=1.4)
    ax.plot(above, spe[above - 1], "o", markersize=7, color=VERMILLION)
    ax.axhline(limit, color=VERMILLION, linewidth=2)
    ax.annotate(f"95% limit = {limit:.2f}", (2, limit), ha="left", va="bottom",
                xytext=(0, 8), textcoords="offset points", color=VERMILLION, fontsize=15)
    largest = int(spe.argmax())
    ax.annotate(f"observation {largest + 1}", (largest + 1, spe[largest]), ha="left", va="center",
                xytext=(10, 0), textcoords="offset points", fontsize=15)
    ax.set_xlabel("Time order")
    ax.set_ylabel("SPE after\n1 component")
    ax.set_ylim(0, 1.12 * spe.max())
    ax.set_xlim(0, len(spe) + 1)
    save(fig, outdir, "temperatures-SPE-after-one-PC.png", dpi=150)


def spe_contributions(data: pd.DataFrame, scaled: pd.DataFrame, scores: np.ndarray,
                      loadings: np.ndarray, outdir: pathlib.Path) -> None:
    """The residuals of the observation with the largest SPE, beside the raw temperatures."""
    residuals = scaled.to_numpy() - np.outer(scores[:, 0], loadings[:, 0])
    row = int((residuals**2).sum(axis=1).argmax())
    before, during = data.iloc[40:50].mean(), data.iloc[50:60].mean()
    print(f"SPE contributions of observation {row + 1}: "
          + ", ".join(f"{c} {v:+.2f}" for c, v in zip(CORNERS, residuals[row])))
    print("mean of observations 51 to 60 minus the mean of 41 to 50 [K]: "
          + ", ".join(f"{c} {v:+.1f}" for c, v in (during - before).items()))

    fig, (bars, raw) = plt.subplots(1, 2, figsize=(13, 5.2), width_ratios=(1, 1.35))
    colours = [BLUE, BLUE, VERMILLION, VERMILLION]
    bars.grid(axis="y", color=GRID, linewidth=0.8)
    bars.bar([PRETTY[c].replace(" ", "\n") for c in CORNERS], residuals[row], color=colours, width=0.65)
    bars.axhline(0, color="black", linewidth=1.0)
    bars.set_ylabel("Contribution to SPE")
    bars.set_title(f"Observation {row + 1}")

    shown = slice(38, 68)
    order = np.arange(1, len(data) + 1)[shown]
    raw.grid(color=GRID, linewidth=0.8)
    raw.axvline(row + 1, color=GREY, linewidth=1.4, linestyle=":")
    for corner, colour, style in zip(CORNERS, colours, ("-", "--", "-", "--")):
        raw.plot(order, data[corner].iloc[shown], style, color=colour, linewidth=2)
    raw.annotate("back corners", (55.5, 298.2), ha="center", color=VERMILLION)
    raw.annotate("front corners", (55.5, 290.3), ha="center", color=BLUE)
    raw.set_ylim(289.5, 299)
    raw.set_xlabel("Time order")
    raw.set_ylabel("Temperature [K]")
    raw.set_title("Raw temperatures")
    fig.tight_layout(w_pad=3)
    save(fig, outdir, "temperatures-SPE-contributions.png", dpi=150)


def empty_axes(outdir: pathlib.Path) -> None:
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    ax.view_init(elev=20, azim=-120)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    # From this angle the corner (1, 1, 0) is behind the box, so the three
    # edges that meet there are dashed.
    hidden = (1, 1, 0)
    corners = list(itertools.product((0, 1), repeat=3))
    for start, end in itertools.combinations(corners, 2):
        # An edge joins two corners that differ in one coordinate only.
        if sum(a != b for a, b in zip(start, end)) == 1:
            ax.plot(*zip(start, end), color="black", linewidth=2,
                    linestyle="--" if hidden in (start, end) else "-")
    centred = {"ha": "center", "va": "center", "fontsize": 22}
    ax.text(0.5, -0.12, -0.08, "$t_1$", **centred)
    ax.text(-0.12, 0.5, -0.08, "$t_2$", **centred)
    ax.text(-0.12, 1.12, 0.5, "SPE", **centred)
    save(fig, outdir, "3d-example-empty.png")


def main(outdir: pathlib.Path) -> None:
    data = temperatures()
    scaled = autoscale(data)
    scores, loadings, explained = principal_components(scaled)

    print(f"{len(data)} observations of {data.shape[1]} thermometers")
    print("correlations:")
    print(data.corr().round(3).to_string())
    print("p1 = " + ", ".join(f"{v:+.3f}" for v in loadings[:, 0]))
    print(f"variance explained by the first component: {100 * explained[0]:.1f}%")

    sequence_plots(data, outdir)
    two_and_three_dimensions(data, outdir)
    first_loading(loadings, outdir)
    spe_plot(scaled, scores, loadings, outdir)
    spe_contributions(data, scaled, scores, loadings, outdir)
    empty_axes(outdir)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
