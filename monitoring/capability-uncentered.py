"""PCR and Cpk as distances from the mean to the specification limits, in steps of 3 sigma.

For the section of the PID book on uncentered processes. Two processes with the same spread and the same
specification limits, one in the middle and one off center. A ruler runs from each mean to both limits; the
shorter one, in orange, is Cpk, and the average of the two is the PCR. The interactive version is in the
book (``_static/js/interactive/capability.js``).

Usage
-----
    uv run --with numpy --with scipy --with matplotlib python capability-uncentered.py [output_dir]

Writes ``capability-uncentered.png`` into ``output_dir`` (default: this script's own directory).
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

BLUE, VERMILLION, GREY = "#0072B2", "#D55E00", "#666666"
LSL, USL, SIGMA = 65, 95, 5

mpl.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.labelsize": 17})


def panel(ax, mean: float) -> None:
    """Draw one process between the specification limits, with both rulers."""
    x = np.linspace(52, 108, 700)
    y = norm.pdf(x, mean, SIGMA)
    ax.fill_between(x, 0, np.where((x >= LSL) & (x <= USL), y, 0), color=BLUE, alpha=0.25, linewidth=0)
    for tail in (x <= LSL, x >= USL):
        ax.fill_between(x[tail], 0, y[tail], color=VERMILLION, alpha=0.85, linewidth=0)
    ax.plot(x, y, color="black", linewidth=2)
    ax.axhline(0, color=GREY, linewidth=1)
    ax.plot([mean, mean], [0, norm.pdf(0) / SIGMA], color=BLUE, linestyle=":", linewidth=2)
    for limit, name, side in ((LSL, "LSL", "right"), (USL, "USL", "left")):
        ax.plot([limit, limit], [-0.0165, 0.098], color="black", linewidth=1.8, linestyle=(0, (5, 3)))
        ax.annotate(name, (limit, 0.092), xytext=(6 if side == "left" else -6, 0), textcoords="offset points", ha=side)
    pcr = (USL - LSL) / (6 * SIGMA)
    ratios = {LSL: (mean - LSL) / (3 * SIGMA), USL: (USL - mean) / (3 * SIGMA)}
    cpk = min(ratios.values())
    for limit, ratio in ratios.items():
        color, way = VERMILLION if ratio == cpk and ratio < pcr else BLUE, np.sign(limit - mean)
        ax.plot([mean, limit], [-0.011, -0.011], color=color, linewidth=5 if color == VERMILLION else 3, solid_capstyle="butt")
        for step in np.arange(0, abs(limit - mean) + 1e-9, 3 * SIGMA):
            ax.plot([mean + way * step] * 2, [-0.015, -0.007], color=color, linewidth=2.5)
        ax.annotate(f"{abs(limit - mean):.0f} / {3 * SIGMA} = {ratio:.2f}", ((mean + limit) / 2, -0.0235), ha="center", color=color, fontsize=16)
    outside = norm.cdf(LSL, mean, SIGMA) + norm.sf(USL, mean, SIGMA)
    ax.set_title(f"Mean {mean}: PCR = {pcr:.2f}, $C_{{pk}}$ = {cpk:.2f}, {100 * outside:.1f}% outside", fontsize=17)
    ax.set(xlim=(52, 108), ylim=(-0.027, 0.098), yticks=[], xticks=range(55, 106, 10), xlabel="Viscosity [cP]")
    print(f"mean {mean}: PCR {pcr:.2f}, Cpk {cpk:.2f}, outside {100 * outside:.2f}%")


def main(outdir: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, mean in zip(axes, (80, 87), strict=True):
        panel(ax, mean)
    path = outdir / "capability-uncentered.png"
    fig.savefig(path, dpi=150)
    with Image.open(path) as image:  # 256 colours: a third of the size
        image.convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
