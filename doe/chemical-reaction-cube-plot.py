"""Cube plot of the 2^3 factorial on a chemical reaction: the conversion at each of the eight runs.

For the chemical-reaction exercise of the "Design and Analysis of Experiments" chapter. The axes
carry the factor names with their low and high settings, so that a corner can be read without the
table of runs. Run from this directory, or pass an output directory.

    python chemical-reaction-cube-plot.py [output_dir]
"""
import itertools
import pathlib
import sys

import matplotlib.pyplot as plt

# In standard order: A varies fastest, then B, then C.
CONVERSION = [72, 73, 66, 87, 70, 73, 67, 87]
BACK = (0.46, 0.46)  # how far the back face is drawn to the right and up


def corner(a, b, c):
    """Position in the drawing of a corner, each coordinate 0 (low) or 1 (high)."""
    return a + BACK[0] * c, b + BACK[1] * c


fig, ax = plt.subplots(figsize=(5.6, 5.4))
corners = [(a, b, c) for c, b, a in itertools.product((0, 1), repeat=3)]
for p, q in itertools.combinations(corners, 2):
    if sum(i != j for i, j in zip(p, q)) == 1:
        ax.plot(*zip(corner(*p), corner(*q)), color="0.35", lw=1.6, zorder=1)
for p, y in zip(corners, CONVERSION):
    x0, y0 = corner(*p)
    ax.scatter(x0, y0, s=130, color="black", zorder=3)
    ax.annotate(str(y), (x0, y0), xytext=(-9, 9), textcoords="offset points", ha="right", va="bottom", fontsize=17)

LABEL = dict(ha="center", va="center", fontsize=12, color="#1f3d7a")
ax.text(0, -0.13, "140", **LABEL)
ax.text(1, -0.13, "160", **LABEL)
ax.text(0.5, -0.13, "A: temperature [°C]", **LABEL)
ax.text(-0.13, 0, "7", **LABEL)
ax.text(-0.13, 1, "8", **LABEL)
ax.text(-0.13, 0.5, "B: pH", rotation=90, **LABEL)
ax.text(1.11, -0.02, "45", **LABEL)
ax.text(1 + BACK[0] + 0.11, BACK[1] - 0.02, "55", **LABEL)
ax.text(1 + BACK[0] / 2 + 0.07, BACK[1] / 2 - 0.02, "C: agitation\nrate [rpm]", **LABEL | {"ha": "left"})
ax.set_xlim(-0.25, 1.75)
ax.set_ylim(-0.24, 1.68)
ax.set_aspect("equal")
ax.axis("off")
out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent
fig.savefig(out / "chemical-reaction-cube-plot-3-factor-system.png", dpi=200, facecolor="white", bbox_inches="tight")
