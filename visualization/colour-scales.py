"""Four uses of colour on one batch tag, for the data-visualization chapter of the PID book.

The chapter's section on colour advises against the rainbow scale and gives three
rules. This figure shows all four on the DuPont polymerization data of Nomikos and
MacGregor (1995), https://openmv.net/info/polymerization: 55 batches, 100 samples
per batch, supplied scaled. One tag, the cooling-medium temperature ``TempC-1``,
is drawn four ways, one per column:

- its value on a rainbow scale (matplotlib's ``jet``), the scale the chapter
  advises against;
- its value on a sequential scale (batlow), which runs from dark to light;
- its deviation from the average trajectory on a diverging scale (vik), whose
  neutral middle is a deviation of zero;
- its trajectories as lines: every batch in grey and batch 54 in one colour.

The three rows show the same panels as three readers see them: in full colour,
with a red-green colour-vision deficiency, and printed in grayscale.

- batlow and vik are two of the Scientific colour maps of F. Crameri
  (https://doi.org/10.5281/zenodo.1243862; MIT License), read from the
  ``cmcrameri`` package. Their case is made in Crameri, Shephard and Heron
  (2020), https://doi.org/10.1038/s41467-020-19160-7.
- The colour-vision deficiency is simulated with the model of Machado, Oliveira
  and Fernandes (2009), https://doi.org/10.1109/TVCG.2009.113, whose matrices
  the ``colorspacious`` package carries: deuteranomaly at full severity, in
  which the medium-wavelength cones respond as the long-wavelength cones do.
- Grayscale keeps the lightness (CIELAB L*) of every colour and removes the rest.

The colours are converted, not the pixels: each row is drawn again with its
colour maps and line colours passed through the conversion, so the text stays
sharp. The chapter shows the Plotly code for the two middle columns of the top
row; ``--scales`` prints the two colour maps as the lists of hex colours that
code uses.

Usage
-----
    uv run --with numpy --with pandas --with matplotlib --with cmcrameri --with colorspacious \\
        python colour-scales.py [output_dir] [--data CSV] [--scales]

Writes ``colour-scales.png`` into ``output_dir`` (default: this script's own
directory). ``--data`` reads a local copy of ``polymerization.csv`` instead of
downloading it.
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cmcrameri import cm
from colorspacious import cspace_convert
from matplotlib.colors import ListedColormap, to_hex, to_rgb

VERMILLION = "#D55E00"  # batch 54, as in the chapter's batch figures
# The other batches. Lighter than the vermillion, so that batch 54 is still the darkest line in grayscale,
# where its colour is lost. Against this grey the vermillion clears the data-viz palette validator's
# colour-vision check with 17.9 Delta E in the worst case.
CONTEXT = "#B0B0B0"
INK = "#222222"
DPI = 200  # 2200 pixels wide: enough for the 900 pixels the book shows it at, on a dense screen
HERE = pathlib.Path(__file__).parent
URL = "https://openmv.net/file/polymerization.csv"
TAG = "TempC-1"
BATCH = 54
STEPS = 11  # colours per scale in the chapter's Plotly code

mpl.rcParams.update(
    {
        # The book shows this figure about 900 pixels wide, so the text is sized for that.
        "font.size": 11,
        "axes.titlesize": 11.5,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)

DEFICIENCY = {"name": "sRGB1+CVD", "cvd_type": "deuteranomaly", "severity": 100}


def full_colour(rgb: np.ndarray) -> np.ndarray:
    return rgb


def red_green_deficiency(rgb: np.ndarray) -> np.ndarray:
    """The colours as a reader with a red-green deficiency sees them (Machado et al., 2009)."""
    return np.clip(cspace_convert(rgb, DEFICIENCY, "sRGB1"), 0, 1)


def grayscale(rgb: np.ndarray) -> np.ndarray:
    """The colours with their lightness kept and their hue and chroma removed."""
    lab = cspace_convert(rgb, "sRGB1", "CIELab")
    lab[..., 1:] = 0
    return np.clip(cspace_convert(lab, "CIELab", "sRGB1"), 0, 1)


ROWS = {
    "Full colour": full_colour,
    "Red-green deficiency\n(simulated)": red_green_deficiency,
    "Grayscale": grayscale,
}


def draw_row(axes, fig, values: pd.DataFrame, seen, titles: bool) -> None:
    """One row of the figure: the tag four ways, in colours as `seen`."""
    scale = lambda cmap: ListedColormap(seen(cmap(np.linspace(0, 1, 256))[:, :3]))  # noqa: E731
    colour = lambda name: seen(np.array(to_rgb(name)))  # noqa: E731
    extent = (0.5, values.shape[1] + 0.5, values.shape[0] + 0.5, 0.5)  # samples across, batch 1 at the top

    deviation = values - values.mean()
    limit = deviation.abs().to_numpy().max()
    # The diverging scale is centred: equal limits on both sides put its neutral middle at a deviation of zero.
    maps = [
        (values, scale(mpl.colormaps["jet"]), {}),
        (values, scale(cm.batlow), {}),
        (deviation, scale(cm.vik), {"vmin": -limit, "vmax": limit}),
    ]
    for ax, (table, cmap, limits) in zip(axes, maps):
        image = ax.imshow(table, cmap=cmap, aspect="auto", extent=extent, interpolation="nearest", **limits)
        fig.colorbar(image, ax=ax, pad=0.03, aspect=24)
        ax.set_yticks([1, 10, 20, 30, 40, 50])
    axes[0].set_ylabel("Batch")

    ax = axes[3]
    samples = values.columns
    for _, row in values.drop(index=BATCH).iterrows():
        ax.plot(samples, row, color=colour(CONTEXT), linewidth=0.8, alpha=0.6)
    ax.plot(samples, values.loc[BATCH], color=colour(VERMILLION), linewidth=2.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0)

    if titles:
        for ax, title in zip(axes, TITLES):
            ax.set_title(title, loc="left")


TITLES = (
    "The value on a\nrainbow scale",
    "The value on a\nsequential scale",
    "The deviation on a\ndiverging scale",
    f"Batch {BATCH} in colour,\nthe others in grey",
)


def figure(values: pd.DataFrame, outdir: pathlib.Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(11, 7.4), sharex=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.05)
    for number, (axes_row, (name, seen)) in enumerate(zip(axes, ROWS.items())):
        draw_row(axes_row, fig, values, seen, titles=number == 0)
        axes_row[0].annotate(
            name, xy=(0, 0.5), xycoords="axes fraction", xytext=(-56, 0), textcoords="offset points",
            rotation=90, ha="center", va="center", fontsize=11.5, fontweight="bold",
        )
    for ax in axes[-1]:
        ax.set_xlabel("Sample")
        ax.set_xticks([1, 25, 50, 75, 100])
    # No transparency is needed, and a file without it is smaller for readers on slow connections.
    fig.savefig(outdir / "colour-scales.png", dpi=DPI, pil_kwargs={"optimize": True})
    plt.close(fig)
    print(f"wrote {outdir / 'colour-scales.png'}")


def print_scales() -> None:
    """The two colour maps as the lists that the chapter's Plotly code carries."""
    for name in ("batlow", "vik"):
        colours = [to_hex(colour) for colour in getattr(cm, name)(np.linspace(0, 1, STEPS))]
        print(name, "=", colours)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", nargs="?", type=pathlib.Path, default=HERE)
    parser.add_argument("--data", default=URL, help="a local copy of polymerization.csv")
    parser.add_argument("--scales", action="store_true", help="print the colour maps as lists of hex colours")
    arguments = parser.parse_args()
    table = pd.read_csv(arguments.data)
    figure(table.pivot(index="batch_id", columns="time", values=TAG), arguments.output_dir)
    if arguments.scales:
        print_scales()
