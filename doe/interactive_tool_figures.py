"""Static figures for the interactive tools of the design-analysis-experiments chapter of the PID book.

Each shows the states of its tool side by side, for the PDF and for print, in the colors of the tool and with the
numbers of the text. The tools are in ``_static/js/interactive/`` of kgdunn/pid-book.

- ``one-at-a-time-two-processes.png``: the same eight runs on a simple process and on one with severe curvature.
- ``interaction-three-systems.png``: no, a small and a large interaction, as lines, as contours and as an equation.
- ``steepest-ascent-three-stages.png``: the first factorial, the second one and the axial runs, with their models.
- ``mixture-one-ingredient.png``: raising one ingredient, in the triangle and as the parts of one blend.

The half fraction has its own script, ``half-fraction-confounding.py``.

Usage
-----
    uv run --with numpy --with matplotlib python interactive_tool_figures.py [output_dir]
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from doe_chapter_figures import ridge_surface  # noqa: E402

BLUE, ORANGE, GREEN, VIOLET, PINK, GREY = "#0072B2", "#D55E00", "#009E73", "#6B3FC0", "#C2188A", "#666666"
mpl.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 16, "axes.titlesize": 17, "axes.axisbelow": True})


def save(fig: plt.Figure, outdir: pathlib.Path, name: str) -> None:
    fig.savefig(outdir / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    Image.open(outdir / name).convert("RGB").quantize(128, dither=Image.Dither.NONE).save(outdir / name, optimize=True)  # a third of the size
    print(f"wrote {outdir / name}")


def value_places(surface, levels, points) -> list[tuple[float, float]]:
    """Where the contours of these levels cross a line of points: the places for their values."""
    points = np.asarray(points)
    z = surface(points[:, 0], points[:, 1])
    return [tuple(points[i]) for level in levels for i in np.flatnonzero(np.diff(np.sign(z - level)))]


def left_ends(lines) -> list[tuple[float, float]]:
    """The left end of each contour line that is long enough for its value."""
    return [tuple(line[line[:, 0].argmin()]) for level in lines.allsegs for line in level if len(line) > 12]


# ---------------------------------------------------------------- one variable at a time
def simple_surface(t, s):
    """A process in which T and S do not interact: the sum of a part of T and a part of S. Its top is as high as the other's."""
    return 93.4 - 90 * (1 - np.exp(-(((t - 330) / 36) ** 2))) - 90 * (1 - np.exp(-(((s - 1) / 1.198) ** 2)))


def one_at_a_time(outdir: pathlib.Path) -> None:
    runs = [(354, 1.5), (338, 1.5), (330, 1.5), (322, 1.5), (330, 1.75), (330, 1.25), (330, 1.0), (330, 0.75)]
    t, s = np.meshgrid(np.linspace(316, 380, 500), np.linspace(0, 2, 500))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), sharey=True, layout="constrained")
    down = np.column_stack([np.linspace(330, 372, 900), np.linspace(1, 0.02, 900)])
    for ax, surface, title, labels in (
        (axes[0], simple_surface, "Simple process", value_places(simple_surface, [30, 40, 50, 60, 70, 80, 90], down)),
        (axes[1], ridge_surface, "Severe curvature", [(351, 0.58), (354.8, 0.48), (357.7, 0.4), (360.7, 0.31), (346, 0.83), (340, 0.27), (362, 0.75), (332, 0.25), (369, 0.95), (324, 0.22), (373, 1.25)]),
    ):
        z = surface(t, s)
        lines = ax.contour(t, s, z, levels=[30, 40, 50, 60, 65, 70, 75, 80, 85, 90] if ax is axes[1] else [30, 40, 50, 60, 70, 80, 90], colors=GREY, linestyles="dotted", linewidths=1.2)
        ax.clabel(lines, fontsize=12, fmt="%g", manual=labels)
        results = [float(surface(*run)) for run in runs]
        best, top = int(np.argmax(results)), np.unravel_index(z.argmax(), z.shape)
        ax.plot([322, 354], [1.5, 1.5], color=BLUE, linewidth=2.5)
        ax.plot([330, 330], [0.75, 1.75], color=BLUE, linewidth=2.5)
        ax.plot(*zip(*runs, strict=True), "o", color=BLUE, markersize=10)
        for number, (x, y) in enumerate(runs, start=1):
            across = y == 1.5 and number < 5
            ax.annotate(str(number), (x, y), xytext=(-6, 9) if across else (-17 if number == best + 1 else -11, -5), textcoords="offset points", ha="right", fontsize=14)
        ax.plot(346, 1.5, "o", color=ORANGE, markersize=10, zorder=4)
        ax.plot(346, 1.5, "o", markerfacecolor="none", markeredgecolor=ORANGE, markersize=22, markeredgewidth=2.2, zorder=4)
        ax.annotate("Base case", (346, 1.5), xytext=(0, 17), textcoords="offset points", ha="center", color=ORANGE, fontsize=15)
        ax.plot(*runs[best], "H", markerfacecolor="none", markeredgecolor=PINK, markersize=25, markeredgewidth=2.5, zorder=5)
        ax.plot(t[top], s[top], "*", color=PINK, markersize=17, zorder=6)
        place = (365, 1.1) if ax is axes[0] else (371.5, 0.56)
        ax.annotate(f"Highest: {z.max():.0f}%", (t[top], s[top]), xytext=place, ha="center", va="center", color=PINK, fontsize=15, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2}, arrowprops={"arrowstyle": "-", "color": PINK, "shrinkB": 8})
        ax.set(title=f"{title}: the best run gives {results[best]:.1f}%", xlabel="Temperature [K]", xlim=(317, 378), ylim=(0, 1.97))
        print(f"  {title}: base case {float(surface(346, 1.5)):.1f}%, best run {best + 1} {results[best]:.1f}%, highest {z.max():.1f}%")
    axes[0].set_ylabel("Substrate concentration [g/L]")
    save(fig, outdir, "one-at-a-time-two-processes.png")


# ---------------------------------------------------------------- interaction
def interaction(outdir: pathlib.Path) -> None:
    systems = [("No interaction", [76, 81, 83, 88]), ("Interaction of 3%", [77, 79, 81, 89]), ("Interaction of 6%", [78, 77, 79, 90])]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.4), layout="constrained", height_ratios=[1, 1.1])
    t, s = np.meshgrid(np.linspace(-1, 1, 120), np.linspace(-1, 1, 120))
    for (top, bottom), (name, (ll, hl, lh, hh)) in zip(axes.T, systems, strict=True):
        effect_low, effect_high = hl - ll, hh - lh
        for (a, b), color, words in (((ll, hl), BLUE, "low S"), ((lh, hh), ORANGE, "high S")):
            top.plot([0, 1], [a, b], "o-", color=color, linewidth=2.8, markersize=11)
            up = color == ORANGE
            for x, value in ((0, a), (1, b)):
                top.annotate(str(value), (x, value), xytext=(-14 if x == 0 else 14, 3 if up else -5), textcoords="offset points", ha="right" if x == 0 else "left", va="center", fontsize=15)
            top.annotate(words, (0.5, (a + b) / 2), xytext=(-6, 9) if up else (6, -20), textcoords="offset points", ha="right" if up else "left", color=color, fontsize=15)
        top.set(title=name, xlim=(-0.35, 1.35), ylim=(70, 95), xticks=[0, 1], xticklabels=["low", "high"], xlabel="Temperature, T")
        top.grid(color="#dddddd")
        b0, bt, bs, bts = (ll + hl + lh + hh) / 4, (hl + hh - ll - lh) / 4, (lh + hh - ll - hl) / 4, (hh + ll - hl - lh) / 4
        lines = bottom.contour(t, s, b0 + bt * t + bs * s + bts * t * s, levels=np.arange(70, 96, 2), colors=GREY, linewidths=1.3)
        bottom.clabel(lines, fontsize=13, fmt="%g")
        for level, color, pair in ((-1, BLUE, (ll, hl)), (1, ORANGE, (lh, hh))):
            bottom.plot([-1, 1], [level, level], "o-", color=color, linewidth=2.8, markersize=11, clip_on=False)
            for x, value in zip((-1, 1), pair, strict=True):
                bottom.annotate(str(value), (x, level), xytext=(0, 12 if level > 0 else -24), textcoords="offset points", ha="center", fontsize=15)
        bottom.plot([-1, -1], [-1, 1], [1, 1], [-1, 1], color="#bbbbbb", linewidth=1.3, zorder=0)
        bottom.set(xlim=(-1.35, 1.35), ylim=(-1.35, 1.3), aspect="equal", xticks=[], yticks=[], xlabel=f"T at low S: {effect_low:+d}%, at high S: {effect_high:+d}%\n$\\hat{{y}} = {b0:.2f} + {bt:.2f}\\,x_T + {bs:.2f}\\,x_S + {bts:.2f}\\,x_T x_S$".replace("-", "−"))
        for side in ("left", "bottom"):
            bottom.spines[side].set_visible(False)
        print(f"  {name}: {b0} {bt} {bs} {bts}")
    axes[0, 0].set_ylabel("Conversion [%]")
    axes[1, 0].set_ylabel("Substrate concentration, S")
    save(fig, outdir, "interaction-three-systems.png")


# ---------------------------------------------------------------- steepest ascent
RESULTS = {  # the runs of the text: temperature, substrate concentration, profit
    "Baseline": (325, 0.75, 407), 1: (320, 0.5, 193), 2: (330, 0.5, 310), 3: (320, 1.0, 468), 4: (330, 1.0, 571), 5: (330, 1.36, 669), 6: (335, 1.97, 688), 7: (340, 2.58, 463),
    8: (331, 1.77, 694), 9: (339, 1.77, 725), 10: (331, 2.17, 620), 11: (339, 2.17, 642), 12: (339, 1.38, 716),
    13: (335, 1.97 - 0.2 * 2**0.5, 720), 14: (335 + 4 * 2**0.5, 1.97, 699), 15: (335, 1.97 + 0.2 * 2**0.5, 610), 16: (335 - 4 * 2**0.5, 1.97, 663),
}  # fmt: skip


def profit(t, s):
    """The true profit, which the experimenter does not know: that of ``RSM-base-case.py``."""
    a, b = (t - 320) / 20, s - 1.5
    return 12 * (18 * a + 10 * b - 5 * a * b - 7 * a**2 - 24 * b**2 + 50) + 2 * np.sin(t) + 2 * np.cos(s)


def steepest_ascent(outdir: pathlib.Path) -> None:
    stages = [  # name, color, runs of the model, center, half ranges, numbers of the runs along the arrow
        ("First factorial", GREEN, [1, 2, 3, 4], "Baseline", (5, 0.25), [5, 6, 7]),
        ("Second factorial", VIOLET, [8, 9, 10, 11], 6, (4, 0.2), [12]),
        ("With axial runs", ORANGE, [8, 9, 10, 11, 6, 13, 14, 15, 16], 6, (4, 0.2), []),
    ]
    t, s = np.meshgrid(np.linspace(315, 352, 400), np.linspace(0.25, 2.75, 400))
    fig, axes = plt.subplots(2, 3, figsize=(17, 12), layout="constrained", height_ratios=[1.75, 1])
    past = []
    for column, (name, color, numbers, center, (ht, hs), steps) in enumerate(stages):
        ax, chart = axes[:, column]
        ct, cs, _ = RESULTS[center]
        y = np.array([RESULTS[n][2] for n in numbers])
        xt, xs = (np.array([(RESULTS[n][i] - middle) / half for n in numbers]) for i, middle, half in ((0, ct, ht), (1, cs, hs)))
        quadratic = len(numbers) > 4

        def terms(u, v, full=quadratic):
            return np.stack([np.ones_like(u), u, v, u * v, *([u**2, v**2] if full else [])], axis=-1)

        b = np.linalg.lstsq(terms(xt, xs), y, rcond=None)[0]
        if quadratic:  # two steps lead to the top of the model
            top = np.linalg.solve([[2 * b[4], b[3]], [b[3], 2 * b[5]]], [-b[1], -b[2]])
            step = top / 2
        else:
            step = np.array([1, b[2] / b[1]])
        print(f"  {name}: {np.round(b, 2).tolist()}, step {np.round(step, 3).tolist()}")
        path = np.array([(ct + k * step[0] * ht, cs + k * step[1] * hs) for k in np.linspace(0, 3, 61)])
        path = path[(path[:, 1] >= 0.25) & (path[:, 1] <= 2.75)]
        far = 3 * (len(path) - 1) / 60

        lines = ax.contour(t, s, profit(t, s), levels=[0, 100, 200, 300, 400, 500, 600, 650, 700, 725, 740], colors=GREY, linestyles="dotted", linewidths=1, alpha=0.8)
        edge = np.column_stack([np.full(2000, 350.3), np.linspace(0.27, 2.73, 2000)])
        ax.clabel(lines, fontsize=10, fmt="%g", manual=[*value_places(profit, [100, 200, 300, 400, 500, 600, 650, 700, 725], edge), (345.7, 1.57)])
        reach = 2.6 if quadratic else 1.5
        gt, gs = np.meshgrid(np.linspace(ct - reach * ht, ct + reach * ht, 90), np.linspace(cs - reach * hs, cs + reach * hs, 90))
        fitted = terms((gt - ct) / ht, (gs - cs) / hs) @ b
        lines = ax.contour(gt, gs, fitted, levels=np.arange(100, 800, 100) if column == 0 else [520, 560, 600, 640, 680, 700, 720, 730] if quadratic else np.arange(620, 740, 20), colors=color, linewidths=1.3)
        ax.clabel(lines, fontsize=11, fmt="%g", manual=left_ends(lines))
        for draw in past:
            draw(ax, 0.4)

        def stage(ax, alpha, *, color=color, own=[n for n in numbers if not (quadratic and n in (6, 8, 9, 10, 11))], ct=ct, cs=cs, ht=ht, hs=hs, path=path, steps=steps, center=center, square=not quadratic):
            """The runs and the arrow of a stage: strong for the stage shown, and faint behind a later one."""
            if square:
                ax.plot(ct + ht * np.array([-1, 1, 1, -1, -1]), cs + hs * np.array([-1, -1, 1, 1, -1]), color=color, linewidth=2.2, alpha=alpha)
            end = path[-1] if alpha == 1 else np.array(RESULTS[steps[-1]][:2])
            ax.annotate("", end, (ct, cs), arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 2.4, "alpha": alpha, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 18}, zorder=3)
            for n in [*own, *steps, center]:
                px, py, _ = RESULTS[n]
                ax.plot(px, py, "o", color=color, markersize=9, alpha=alpha, zorder=4)
                if alpha == 1:
                    above, below, left = n in (3, 4, 10, 11), n in (1, 2, 8, 9), n in (5, 6, 7, 15, 16)
                    words = "" if n == 6 and center == 6 and not square else str(n)
                    offset, side = ((0, 9), "center") if above else ((0, -21), "center") if below else ((-9, 5), "right") if left else ((9, 4), "left")
                    ax.annotate(words, (px, py), xytext=offset, textcoords="offset points", ha=side, fontsize=14, fontweight="bold", color=color, zorder=5)
            if alpha == 1:
                ax.plot(ct, cs, "o", markerfacecolor="none", markeredgecolor=color, markersize=18, markeredgewidth=2, zorder=4)

        stage(ax, 1)
        past.append(stage)
        if quadratic:
            at = (ct + top[0] * ht, cs + top[1] * hs)
            ax.plot(*at, "o", markerfacecolor="white", markeredgecolor=color, markersize=12, markeredgewidth=2.4, zorder=5)
            ax.annotate("top of the model", (345.4, 1.24), ha="center", color=color, fontsize=13, fontweight="bold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85})
        ax.set(xlim=(315, 352), ylim=(0.25, 2.75), xlabel="Temperature [K]")
        ax.set_title(name, color=color, fontweight="bold")

        k = np.linspace(0, far, 120)
        chart.plot(k, profit(ct + k * step[0] * ht, cs + k * step[1] * hs), ":", color=GREY, linewidth=2)
        chart.plot(k, terms(k * step[0], k * step[1]) @ b, "--", color=color, linewidth=2.4)
        for at_step, n in enumerate([center, *steps]):
            chart.plot(at_step, RESULTS[n][2], "o", color=color, markersize=10)
            chart.annotate(str(n), (at_step, RESULTS[n][2]), xytext=(10, -18 if column < 2 and n != "Baseline" else -6), textcoords="offset points", fontsize=14, fontweight="bold", color=color)
        if quadratic:
            chart.plot(2, terms(*top) @ b, "o", markerfacecolor="white", markeredgecolor=color, markersize=12, markeredgewidth=2.4)
        names = ["", r"\,x_T", r"\,x_S", r"\,x_T x_S", r"\,x_T^2", r"\,x_S^2"]
        parts = [f"{b[0]:.2f}".rstrip("0").rstrip("."), *(f"{'-' if v < 0 else '+'} {abs(v):.2f}{n}" for v, n in zip(b[1:], names[1:], strict=False))]
        equation = rf"$\hat{{y}} = {' '.join(parts[:4])}$" + (rf"${' '.join(parts[4:])}$" if quadratic else "")
        chart.set_title(equation.replace("$$", "$\n$") if quadratic else equation, color=color, fontsize=15)
        chart.set(xlabel="Steps along the arrow", xlim=(-0.15, 3.15), xticks=range(4))
        chart.margins(y=0.13)
        chart.grid(color="#dddddd")
    axes[0, 0].set_ylabel("Substrate concentration [g/L]")
    axes[1, 0].set_ylabel("Profit [$ per day]")
    save(fig, outdir, "steepest-ascent-three-stages.png")


# ---------------------------------------------------------------- mixture
def mixture(outdir: pathlib.Path) -> None:
    colors, height = (BLUE, ORANGE, GREEN), np.sqrt(3) / 2

    def place(blend):
        return blend[2] + blend[0] / 2, blend[0] * height

    start, raised = (0.3, 0.3, 0.4), (0.5, 0.3 * 0.5 / 0.7, 0.4 * 0.5 / 0.7)
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(14, 6), layout="constrained", width_ratios=[1.15, 1])
    for v in np.arange(0.2, 0.99, 0.2):
        for i in range(3):
            ends = []
            for k in range(3):
                if k != i:
                    p = [0.0, 0.0, 0.0]
                    p[i], p[k] = v, 1 - v
                    ends.append(place(p))
            ax.plot(*zip(*ends, strict=True), color="#dddddd", linewidth=1)
    corners = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    ax.plot(*zip(*map(place, [*corners, corners[0]]), strict=True), color="black", linewidth=1.8)
    ax.plot(*zip(place(corners[0]), place((0, 3 / 7, 4 / 7)), strict=True), "--", color=BLUE, linewidth=2)
    ax.annotate("", place(raised), place(start), arrowprops={"arrowstyle": "-|>", "color": BLUE, "linewidth": 2.6, "shrinkA": 0, "shrinkB": 5, "mutation_scale": 18})
    for blend, words, size in ((start, "(0.30, 0.30, 0.40)", 9), (raised, "(0.50, 0.214, 0.286)", 13)):
        ax.plot(*place(blend), "o", color=BLUE, markersize=size)
        ax.annotate(words, place(blend), xytext=(14, -4), textcoords="offset points", fontsize=14, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    for i, (corner, offset, side) in enumerate(zip(corners, ((0, 10), (-10, -4), (10, -4)), ("center", "right", "left"), strict=True)):
        ax.annotate(f"$x_{i + 1} = 1$", place(corner), xytext=offset, textcoords="offset points", ha=side, color=colors[i], fontsize=17)
    ax.set(aspect="equal", xlim=(-0.2, 1.2), ylim=(-0.06, 0.97))
    ax.axis("off")
    for row, blend in ((1, start), (0, raised)):
        left = 0.0
        for i, part in enumerate(blend):
            bars.barh(row, part, left=left, height=0.5, color=colors[i])
            bars.text(left + part / 2, row, f"$x_{i + 1}$\n{part:.3f}", ha="center", va="center", color="white", fontsize=15)
            left += part
        bars.text(0, row + 0.31, f"$x_2 / x_3 = {blend[1] / blend[2]:.2f}$, and the sum is {left:.0f}", fontsize=15)
        print(f"  blend {np.round(blend, 3).tolist()}, ratio {blend[1] / blend[2]:.2f}, sum {left:.3f}")
    bars.set(xlim=(0, 1), ylim=(-0.5, 1.6))
    bars.axis("off")
    save(fig, outdir, "mixture-one-ingredient.png")


if __name__ == "__main__":
    outdir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    for figure in (one_at_a_time, interaction, steepest_ascent, mixture):
        figure(outdir)
