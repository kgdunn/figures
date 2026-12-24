"""Statistical tables for the normal and t-distribution, as one figure.

Writes ``Statistical-tables.png``: two plots of the cumulative normal
distribution with the table that each one reads, and the t-distribution
(5 degrees of freedom) beside its table of tail values.

Every number in the tables is computed here from ``scipy.stats`` and
rounded once, from full precision, to a fixed number of significant
figures.

Usage
-----
    uv run --with numpy --with scipy --with matplotlib python statistical_tables.py [output_dir]
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, t

mpl.rcParams["font.family"] = "DejaVu Sans"  # ships with matplotlib, so the figure is the same on any machine
DPI = 150
GREY, STRIPE = "#b3b3b3", "#e6e6e6"

Z_VALUES = [-3, -2.75, -2.5, -2.25, -2, -1.8, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 1.8, 2, 2.25, 2.5, 2.75, 3]
AREAS = [0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.3, 0.5]
AREAS += [0.7, 0.9, 0.925, 0.95, 0.975, 0.99, 0.995, 0.9975, 0.999]
# 8 and 18 are the degrees of freedom of the chapter's two worked examples.
DEGREES_OF_FREEDOM = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 30, 60, np.inf]
TAIL_AREAS = [0.4, 0.25, 0.1, 0.05, 0.025, 0.01, 0.005]


def sig(value: float, figures: int) -> str:
    """Write ``value`` to a number of significant figures, keeping trailing zeros."""
    decimals = figures - 1 - (0 if value == 0 else int(np.floor(np.log10(abs(value)))))
    return f"{value:.{max(decimals, 0)}f}"


def draw_table(ax, header, rows, *, widths=None, bold_row: int | None = None, fontsize: float = 11):
    """Draw a striped table that fills the axes; ``widths`` are the columns' widths against each other."""
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=header, cellLoc="center", bbox=[0, 0, 1, 1], colWidths=widths)
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(GREY if row == 0 else (STRIPE if row % 2 == 0 else "white"))
        if row == 0:
            cell.set_height(cell.get_height() * 2.2)
            cell.set_text_props(weight="bold")
        elif bold_row is not None and row == bold_row + 1:
            cell.set_text_props(weight="bold")


def cumulative_plot(ax, points: np.ndarray, *, read_area: bool):
    """Plot the cumulative normal curve and one arrow showing how to read it."""
    z = np.linspace(-3.2, 3.2, 400)
    ax.plot(z, norm.cdf(z), color="black", lw=1.8)
    ax.plot(points, norm.cdf(points), "o", color="black", mfc="white", ms=4.5, mew=1.4)
    ax.set(
        xlabel="z",
        ylabel="q = cumulative area under the normal distribution",
        xlim=(-3.25, 3.25),
        ylim=(-0.03, 1.03),
    )
    ax.grid(ls=":", color="0.6")
    arrow = {"arrowstyle": "->", "color": "black", "lw": 1.2}
    if read_area:  # start at z on the horizontal axis, read the area on the vertical axis
        z0 = -0.6
        ax.plot([z0, z0], [-0.03, norm.cdf(z0)], color="black", lw=1.2)
        ax.annotate("", xy=(-3.25, norm.cdf(z0)), xytext=(z0, norm.cdf(z0)), arrowprops=arrow)
        ax.text(-2.8, norm.cdf(z0) + 0.035, "norm.cdf(z)", fontsize=11)
    else:  # start at the area on the vertical axis, read z on the horizontal axis
        q0 = 0.65
        ax.plot([-3.25, norm.ppf(q0)], [q0, q0], color="black", lw=1.2)
        ax.annotate("", xy=(norm.ppf(q0), -0.03), xytext=(norm.ppf(q0), q0), arrowprops=arrow)
        ax.text(-2.8, q0 + 0.035, "norm.ppf(q)", fontsize=11)


def main(outdir: pathlib.Path) -> None:
    fig = plt.figure(figsize=(10.24, 14.4))
    fig.text(
        0.5,
        0.985,
        "Normal distribution",
        ha="center",
        va="top",
        fontsize=17,
        weight="bold",
    )

    # Top: the two ways of reading the cumulative normal curve.
    area_below = norm.cdf(Z_VALUES)
    z_for_area = norm.ppf(AREAS)
    cumulative_plot(fig.add_axes([0.09, 0.715, 0.39, 0.245]), np.array(Z_VALUES), read_area=True)
    cumulative_plot(fig.add_axes([0.57, 0.715, 0.39, 0.245]), z_for_area, read_area=False)

    # Middle: the table each plot reads.
    draw_table(
        fig.add_axes([0.09, 0.355, 0.39, 0.32]),
        ["z", "q = cumulative area under\nthe normal distribution"],
        [[f"{z:.2f}", sig(q, 4)] for z, q in zip(Z_VALUES, area_below)],
        widths=[1, 1.5],
        bold_row=Z_VALUES.index(0),
    )
    draw_table(
        fig.add_axes([0.57, 0.355, 0.39, 0.32]),
        ["q = cumulative area under\nthe normal distribution", "z"],
        [[f"{q:g}", sig(z, 4)] for q, z in zip(AREAS, z_for_area)],
        widths=[1.5, 1],
        bold_row=AREAS.index(0.5),
    )

    fig.add_artist(plt.Line2D([0.02, 0.98], [0.338, 0.338], color="black", lw=2.5))
    fig.text(0.68, 0.325, "t-distribution", ha="center", va="top", fontsize=17, weight="bold")

    # Bottom left: the tail area that the t-table refers to.
    ax = fig.add_axes([0.03, 0.03, 0.40, 0.29])
    z = np.linspace(-5, 5, 500)
    tail = z >= 1.5
    ax.plot(z, t.pdf(z, df=5), color="black", lw=2)
    ax.fill_between(z[tail], t.pdf(z[tail], df=5), color="#f8766d")
    ax.axvline(0, color="black", lw=0.8)
    ax.annotate(
        "",
        xy=(1.5, 0.11),
        xytext=(0, 0.11),
        arrowprops={"arrowstyle": "->", "color": "black"},
    )
    ax.text(0.75, 0.085, "z", ha="center", fontsize=15)
    ax.set(xlim=(-5, 5), ylim=(0, 0.39), yticks=[], xticks=[-4, -2, 0, 2, 4])
    ax.tick_params(labelsize=13)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)

    # Bottom right: z-value for each tail area and number of degrees of freedom.
    fig.text(
        0.70,
        0.292,
        "z-value when the area under the tail is",
        ha="center",
        va="top",
        fontsize=12,
        weight="bold",
    )
    draw_table(
        fig.add_axes([0.44, 0.03, 0.54, 0.245]),
        ["Degrees\nof freedom", *[f"{area:g}" for area in TAIL_AREAS]],
        [
            [
                "Infinite" if np.isinf(dof) else f"{dof:g}",
                *[sig(t.ppf(1 - area, df=dof), 3) for area in TAIL_AREAS],
            ]
            for dof in DEGREES_OF_FREEDOM
        ],
        fontsize=10.5,
        widths=[1.7, *[1] * len(TAIL_AREAS)],
    )

    fig.savefig(outdir / "Statistical-tables.png", dpi=DPI, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
