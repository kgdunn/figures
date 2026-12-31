"""460 tablet spectra in one display, before and after the mean spectrum is subtracted.

For an exercise of the data-visualization chapter of the PID book. The tablet spectra,
https://openmv.net/info/tablet-spectra, are 460 pharmaceutical tablets measured at 650
wavelengths, from 600 to 1898 nm in steps of 2 nm.

- Top: every spectrum as a thin, transparent line, so that the lines darken where many lie.
  The shape that all tablets share fills the axis.
- Bottom: the same spectra minus the mean spectrum, so that the differences between tablets
  fill the axis. A second group of tablets lies above the others; a band marks the
  wavelengths over which the script counts them.

The chapter shows the equivalent Plotly code; the committed figure is this matplotlib rendering.

Usage
-----
    uv run --with numpy --with pandas --with matplotlib --with pillow python spectra-overlay.py [output_dir] [--data CSV]

Writes ``spectra-overlay.png`` into ``output_dir`` (default: this script's own directory).
``--data`` reads a local copy of ``tablet-spectra.csv`` instead of downloading it.
"""

from __future__ import annotations

import argparse
import io
import pathlib

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

BAND = (1450, 1650)  # the second group is counted over these wavelengths [nm]
ABOVE = 0.3  # a tablet is in the second group if its mean over the band is this far above the mean spectrum
BAND_FILL = "#F2D9C7"
INK = "#222222"
GRID = "#E3E3E3"
DPI = 160
HERE = pathlib.Path(__file__).parent
URL = "https://openmv.net/file/tablet-spectra.csv"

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


def save(fig, outdir: pathlib.Path, name: str) -> None:
    """Write the figure as a PNG with a palette of 32 colours: the same image in a smaller file."""
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=DPI)
    plt.close(fig)
    image = Image.open(buffer).convert("RGB").quantize(32, dither=Image.Dither.NONE)
    image.save(outdir / name, optimize=True)
    print(f"wrote {outdir / name}")


def main(outdir: pathlib.Path, data: str) -> None:
    spectra = pd.read_csv(data, header=None, index_col=0)
    spectra.columns = range(600, 1900, 2)  # wavelength [nm]
    centred = spectra - spectra.mean()

    between = (spectra.quantile(0.95) - spectra.quantile(0.05)).median()
    print(f"between tablets: {between / np.ptp(spectra.mean()):.2f} of the range of the mean spectrum")
    group = centred.loc[:, BAND[0] : BAND[1]].mean(axis=1) > ABOVE
    print(f"{group.sum()} of {len(spectra)} tablets lie more than {ABOVE} above the mean spectrum")

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, layout="constrained")
    line = {"color": "black", "alpha": 0.08, "linewidth": 0.5}
    top.plot(spectra.columns, spectra.T.to_numpy(), **line)
    top.set_title("Every spectrum as a line")
    top.set_ylabel("Absorbance")

    bottom.axvspan(*BAND, color=BAND_FILL, linewidth=0, zorder=0)
    bottom.plot(centred.columns, centred.T.to_numpy(), **line)
    bottom.annotate(
        f"{group.sum()} tablets lie above the others",
        xy=(1500, 0.88), xytext=(1290, 1.75), ha="center", va="center", fontsize=10, color=INK,
        arrowprops={"arrowstyle": "-", "color": "0.3", "linewidth": 0.8, "shrinkA": 2, "shrinkB": 2},
    )
    bottom.set_title("The same spectra minus the mean spectrum")
    bottom.set_ylabel("Absorbance minus the mean")
    bottom.set_xlabel("Wavelength [nm]")
    for ax in (top, bottom):
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_xlim(600, 1900)
    save(fig, outdir, "spectra-overlay.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", nargs="?", type=pathlib.Path, default=HERE)
    parser.add_argument("--data", default=URL, help="a local copy of tablet-spectra.csv")
    arguments = parser.parse_args()
    main(arguments.output_dir, arguments.data)
