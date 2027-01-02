"""Static figures for the interactive tools of the latent-variable-modelling chapter of the PID book.

Each shows the states of its tool side by side, for the PDF and for print, in the colors of the tool and with the
numbers of the text. The tools are in ``_static/js/interactive/`` of kgdunn/pid-book.

- ``first-component-and-what-is-left.png``: a swarm turned onto a fixed line: a poor way, the first and the second component, and the score plot.
- ``pastry-scores-and-contributions.png``: two pastries in the biplot, and the terms of their scores t1.
- ``T2-and-SPE-of-a-room.png``: three observations of four thermometers, with the limits for T2 and SPE.
- ``../pls/pca-pls-least-squares-directions.png``: the lines of PCA, PLS and least squares for the same data.
- ``Q2-and-noise.png``: R2 and Q2 against the number of components, with little and with much noise.

Usage
-----
    uv run --with 'process-improve[all]' --with matplotlib --with pillow python interactive_tool_figures.py [output_dir]
"""

from __future__ import annotations

import os
import pathlib
import sys
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, VIOLET, PINK, GREY = "#0072B2", "#D55E00", "#009E73", "#6B3FC0", "#C2188A", "#666666"
LIGHT_ORANGE = "#E89A5B"
mpl.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 16, "axes.titlesize": 17, "axes.axisbelow": True})


def save(fig: plt.Figure, path: pathlib.Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if "FIGURE_SCRIPT_CHECK" in os.environ:  # tools/check_figure_scripts.py runs the script, and writes no picture
        return
    Image.open(path).convert("RGB").quantize(128, dither=Image.Dither.NONE).save(path, optimize=True)  # a third of the size
    print(f"wrote {path}")


def autoscale(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)


def components(x) -> tuple[np.ndarray, np.ndarray]:
    """The variances and the loading vectors of centered data, each with its largest entry positive."""
    _, s, p = np.linalg.svd(x, full_matrices=False)
    p *= np.sign(p[np.arange(len(p)), np.abs(p).argmax(axis=1)])[:, None]
    return s**2 / (len(x) - 1), p


# ---------------------------------------------------------------- the first component
def swarm() -> np.ndarray:
    """24 observations of three correlated variables, centered and scaled."""
    chosen = np.linalg.cholesky(np.array([[1, 0.78, 0.35], [0.78, 1, 0.25], [0.35, 0.25, 1]]))
    return autoscale(np.random.default_rng(103).standard_normal((24, 3)) @ chosen.T).round(2)


def first_component(outdir: pathlib.Path) -> None:
    """As in the tool, the line stays where it is, and the swarm turns with its axes."""
    x = swarm()
    _, p = components(x)

    def about(axis: int, angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        i, j = [(1, 2), (2, 0), (0, 1)][axis]
        m = np.eye(3)
        m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
        return m

    best = about(0, 0.9) @ p  # turned about the line: any such turn has the same scores
    along = np.array([p[1], np.cross(p[0], p[1]), p[0]])  # the reader looks along the first line, and sees what it left over
    fig, axes = plt.subplots(4, 2, figsize=(13, 13.6), layout="constrained", height_ratios=[6.2, 1, 6.2, 1])
    states = (
        ("Some direction", about(1, 0.6) @ about(2, 1.15) @ best, 1, False),
        ("The first component", best, 1, False),
        ("The second component, in what $t_1$ has left over", along, 2, False),
        ("Both components: the score plot", p, 2, True),
    )
    for n, (title, view, found, scores) in enumerate(states):
        ax, bar = axes[2 * (n // 2), n % 2], axes[2 * (n // 2) + 1, n % 2]
        seen = x @ view.T
        for k in range(3):
            across, upwards = view[:2, k]
            ax.plot([-2.3 * across, 2.3 * across], [-2.3 * upwards, 2.3 * upwards], color=GREY, linewidth=1, linestyle=(0, (3, 4)))
            ax.text(2.6 * across, 2.6 * upwards, f"$x_{k + 1}$", color=GREY, ha="center", va="center")
        line, name = (GREEN, "$t_2$") if found == 2 and not scores else (BLUE, "$t_1$")
        ax.plot([-2.95, 2.95], [0, 0], color=line, linewidth=3)
        ax.text(3.05, 0, name, color=line, fontsize=18, va="center")
        if scores:
            ax.plot([0, 0], [-2.6, 2.6], color=GREEN, linewidth=3)
            ax.text(0.12, 2.6, "$t_2$", color=GREEN, fontsize=18, va="center")
        else:
            for a, b in seen[:, :2]:
                ax.plot([a, a], [b, 0], color=ORANGE, linewidth=1.5)
            ax.plot(seen[:, 0], 0 * seen[:, 0], "o", color=line, markersize=8, markeredgewidth=0)
        if found == 2 and not scores:  # the first line points at the reader
            ax.plot(0, 0, "o", color="white", markeredgecolor=BLUE, markeredgewidth=2.2, markersize=15)
            ax.plot(0, 0, "o", color=BLUE, markersize=6)
            ax.text(0.2, 0.32, "$t_1$", color=BLUE, fontsize=18, va="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.plot(seen[:, 0], seen[:, 1], "o", color="black", markersize=8, markeredgewidth=0)
        ax.set(aspect="equal", xlim=(-3.1, 3.5), ylim=(-2.8, 2.85), title=title)
        ax.axis("off")
        own = [round(float((x @ w).var(ddof=1)), 2) for w in ([view[0]] if found == 1 else p[:2])]
        parts, left = [*own, round(3 - sum(own), 2)], 0.0
        for value, name, color in zip(parts, [*["$t_1$", "$t_2$"][:found], "rest"], [*[BLUE, GREEN][:found], ORANGE], strict=True):
            bar.barh(0, value, left=left, height=0.8, color=color)
            bar.text(left + value / 2, 0, f"{value:.2f}", ha="center", va="center", color="white", fontsize=16 if value > 0.3 else 11, fontweight="bold")
            bar.text(left + value / 2, -0.52, name, ha="center", va="top", color=color)
            left += value
        bar.set(xlim=(0, 3), ylim=(-1.3, 1.15))
        bar.text(0, 0.5, "Variance of the scores, and the rest", va="bottom")
        bar.axis("off")
        print(f"  {title}: {parts}, sum {sum(parts):.2f}")
    save(fig, outdir / "first-component-and-what-is-left.png")


# ---------------------------------------------------------------- contributions to a score
def adding(values) -> np.ndarray:
    """The values with two decimals that add up to their sum with two decimals, as the tool rounds them."""
    hundreds = 100 * np.asarray(values)
    low = np.floor(hundreds + 1e-9)
    low[np.argsort(low - hundreds)[: int(round(hundreds.sum()) - low.sum())]] += 1
    return low / 100


def contributions(outdir: pathlib.Path) -> None:
    food = pd.read_csv("https://openmv.net/file/food-texture.csv", index_col=0)
    x = autoscale(food)
    variance, p = components(x)
    t = x @ p.T
    fig, (ax, *panels) = plt.subplots(1, 3, figsize=(17, 6), layout="constrained", width_ratios=[1.25, 1, 1])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.plot(t[:, 0], t[:, 1], "o", color="#9aa3ad", markersize=7)
    places = ((8, -12), (-4, 10), (6, 4), (-6, -14), (4, 8))  # of the names, in points from the tips
    for name, (a, b), (dx, dy) in zip(food.columns, 5 * p[:2].T, places, strict=True):  # as in the biplot of the text
        ax.annotate("", (a, b), (0, 0), arrowprops={"arrowstyle": "-|>", "color": LIGHT_ORANGE, "linewidth": 2.2, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 18})
        ax.annotate(name, (a, b), xytext=(dx, dy), textcoords="offset points", color="#c96a1c", ha="left" if dx > 0 else "right", va="center")
    for number, bars in zip((33, 36), panels, strict=True):
        i = number - 1
        ax.plot([0, t[i, 0]], [t[i, 1]] * 2, color=BLUE, linewidth=3)
        ax.plot(*t[i, :2], "o", color=BLUE, markersize=13)
        ax.annotate(f"{number}", t[i, :2], xytext=(0, 12), textcoords="offset points", ha="center", color=BLUE, fontweight="bold")
        terms = x[i] * p[0]
        bars.bar(range(5), terms, color=BLUE, width=0.6)
        for k, (v, words) in enumerate(zip(terms, adding(terms), strict=True)):
            bars.text(k, v + np.sign(v) * 0.05, f"{words:+.2f}".replace("-", "\N{MINUS SIGN}"), ha="center", va="bottom" if v > 0 else "top")
        bars.axhline(0, color="black", linewidth=1)
        bars.set(xticks=range(5), ylim=(-1.7, 1.7), title=f"Pastry {number}: $t_1$ = {t[i, 0]:.2f}".replace("-", "\N{MINUS SIGN}"), ylabel="Contribution to $t_1$" if number == 33 else "")
        bars.set_xticklabels(food.columns, fontsize=13)
        print(f"  pastry {number}: {terms.round(3).tolist()}, sum {terms.sum():.3f}")
    ax.set(xlabel=f"Score $t_1$ [{variance[0] / 5:.0%}]", ylabel=f"Score $t_2$ [{variance[1] / 5:.0%}]", xlim=(-4.9, 4.9), ylim=(-3.4, 4.7))
    save(fig, outdir / "pastry-scores-and-contributions.png")


# ---------------------------------------------------------------- T2 and SPE
def room(outdir: pathlib.Path) -> None:
    from process_improve.multivariate import PCA

    data = pd.read_csv("https://openmv.net/file/room-temperature.csv").drop(columns="Date")
    x = autoscale(data)
    _, p = components(x)
    t = x @ p[0]
    off = np.linalg.norm(x - np.outer(t, p[0]), axis=1)
    from scipy.stats import f

    spe_limit = float(PCA(n_components=1).fit(pd.DataFrame(x)).spe_limit(0.95))
    n, s = len(x), t.std(ddof=1)
    t2_limit = (n - 1) * (n + 1) / (n * (n - 1)) * f.ppf(0.95, 1, n - 1)
    print(f"  limits: T2 {t2_limit:.3f}, SPE {spe_limit:.3f}")
    fig = plt.figure(figsize=(16, 6.4), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=[1.15, 1])
    ax = fig.add_subplot(grid[:, 0])
    t2 = (t / s) ** 2
    ax.fill([0, t2_limit, t2_limit, 0], [0, 0, spe_limit, spe_limit], color=BLUE, alpha=0.1)
    ax.plot([t2_limit, t2_limit], [0, 3.9], "--", color=BLUE, linewidth=2)
    ax.axhline(spe_limit, linestyle="--", color=ORANGE, linewidth=2)
    ax.text(t2_limit + 0.06, 3.75, "95% limit for $T^2$", color=BLUE)
    ax.text(5.95, spe_limit + 0.07, "95% limit for SPE", color=ORANGE, ha="right")
    ax.plot(t2, off, "o", color="#9aa3ad", markersize=5)
    for row, (number, name) in enumerate(((9, "Warm room"), (51, "Dip at the front"), (131, "Spike at the back left"))):
        i = number - 1
        ax.plot([0, t2[i]], [0, 0], color=BLUE, linewidth=6, solid_capstyle="butt", clip_on=False)
        ax.plot([t2[i], t2[i]], [0, off[i]], color=ORANGE, linewidth=2.5)
        ax.plot(t2[i], off[i], "o", color="black", markersize=11)
        ax.annotate(f"{number}", (t2[i], off[i]), xytext=(11, 5), textcoords="offset points", fontweight="bold")
        bars = fig.add_subplot(grid[row, 1])
        places = [2, 3, 0, 1]
        bars.bar(range(4), x[i, places], color=GREY, width=0.55)
        for k, v in enumerate(x[i, places]):
            bars.text(k, v + np.sign(v) * 0.15, f"{v:+.1f}".replace("-", "\N{MINUS SIGN}"), ha="center", va="bottom" if v > 0 else "top", fontsize=13)
        bars.axhline(0, color="black", linewidth=1)
        bars.set(xlim=(-0.6, 3.6), ylim=(-3.9, 3.4), yticks=[-2, 0, 2], xticks=range(4), xticklabels=["Back left", "Back right", "Front left", "Front right"] if row == 2 else [])
        bars.set_title(f"{number}. {name}: $T^2$ = {t2[i]:.2f}, SPE = {off[i]:.2f}", loc="left", fontsize=16)
        if row == 1:
            bars.set_ylabel("Scaled temperatures")
        print(f"  observation {number}: T2 {t2[i]:.2f}, SPE {off[i]:.2f}, scaled {x[i].round(2).tolist()}")
    ax.set(xlim=(0, 6), ylim=(0, 4), xlabel="Along the model: $T^2$", ylabel="Off the model: SPE")
    save(fig, outdir / "T2-and-SPE-of-a-room.png")


# ---------------------------------------------------------------- PCA, PLS and least squares
def two_predictors() -> np.ndarray:
    """30 observations of x1, x2 and y, scaled, with correlations of 0.6 (x1, x2), 0.8 (x1, y) and 0.2 (x2, y)."""
    z = np.random.default_rng(3).standard_normal((30, 3))
    z = np.linalg.qr(z - z.mean(axis=0))[0] * np.sqrt(29)
    return autoscale((z @ np.linalg.cholesky(np.array([[1, 0.6, 0.8], [0.6, 1, 0.2], [0.8, 0.2, 1]])).T).round(2))


def directions(outdir: pathlib.Path) -> None:
    x, y = np.split(two_predictors(), [2], axis=1)
    y = y[:, 0]
    angles = np.arange(-90, 91)
    w = np.column_stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))])
    spread = (x @ w.T).std(axis=0, ddof=1)
    r = np.array([abs(np.corrcoef(x @ v, y)[0, 1]) for v in w])
    fig = plt.figure(figsize=(16, 10), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.75, 1])
    low = fig.add_subplot(grid[1, :])
    for curve, name, color in ((spread, "Spread of the scores", BLUE), (spread * r, "Covariance with $y$", VIOLET), (r, "Correlation with $y$", GREEN)):
        low.plot(angles, curve / curve.max(), color=color, linewidth=3, label=name)
        low.plot(angles[curve.argmax()], 1, "o", color=color, markersize=11)
    low.set(xlim=(-90, 90), ylim=(0, 1.08), xticks=range(-90, 91, 45), xlabel="Angle of the line with the $x_1$-axis [degrees]", ylabel="Fraction of its\nlargest value")
    low.legend(loc="lower center", frameon=False)
    shades = mpl.colors.LinearSegmentedColormap.from_list("y", ["white", PINK])
    for column, (name, curve, color) in enumerate((("PCA: most spread", spread, BLUE), ("PLS: most covariance", spread * r, VIOLET), ("Least squares: most correlation", r, GREEN))):
        k = int(curve.argmax())
        ax = fig.add_subplot(grid[0, column])
        scores = x @ w[k]
        for point, score in zip(x, scores, strict=True):
            ax.plot(*zip(point, score * w[k], strict=True), color="#bbbbbb", linewidth=1.2)
        ax.plot(*np.outer([-2.9, 2.9], w[k]).T, color=color, linewidth=3.5)
        ax.scatter(*x.T, c=y, cmap=shades, edgecolor=PINK, s=80, zorder=3)
        ax.set(aspect="equal", xlim=(-3, 3), ylim=(-3, 3), xlabel="$x_1$", ylabel="$x_2$" if column == 0 else "", xticks=[-2, 0, 2], yticks=[-2, 0, 2])
        ax.set_title(f"{name}\n{spread[k]:.3f} × {r[k]:.3f} = {spread[k] * r[k]:.2f}", color=color)
        print(f"  {name}: {angles[k]} degrees, spread {spread[k]:.3f}, r {r[k]:.3f}, covariance {spread[k] * r[k]:.3f}")
    save(fig, (outdir if outdir != HERE else HERE.parent / "pls") / "pca-pls-least-squares-directions.png")


# ---------------------------------------------------------------- the number of components
def simulate(noise: float) -> np.ndarray:
    """The first data set of the tool: 40 observations, 8 variables, 3 components. As in tools/make_components_data.py."""
    rng = np.random.default_rng(0)
    scores = rng.standard_normal((40, 3)) * [1.6, 1.15, 0.8]
    loadings = np.linalg.qr(rng.standard_normal((8, 3)))[0] * np.sqrt(8 / 3)
    return scores @ loadings.T + noise * rng.standard_normal((40, 8))


def noise_and_q2(outdir: pathlib.Path) -> None:
    from process_improve.multivariate import PCA

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6), layout="constrained", sharey=True)
    for ax, noise, words in zip(axes, (0.3, 0.9), ("Little noise", "Much noise"), strict=True):
        x = simulate(noise)
        s2 = np.linalg.svd(autoscale(x), compute_uv=False) ** 2
        r2 = np.cumsum(s2)[:7] / s2.sum()
        q2 = PCA.select_n_components(pd.DataFrame(x), max_components=7, cv=7, cv_scheme="ekf", n_repeats=3, random_state=1).q2.to_numpy()
        top, a = int(q2.argmax()), np.arange(1, 8)
        ax.axvspan(2.52, 3.48, color=BLUE, alpha=0.1)
        ax.bar(a - 0.2, r2, width=0.38, color=BLUE, label="$R^2$")
        for k, v in enumerate(q2):
            ax.bar(a[k] + 0.2, v, width=0.38, color=VIOLET, alpha=1 if k == top else 0.5, label="$Q^2$" if k == top else None)
        ax.plot(top + 1.2, q2[top] + 0.06, "v", color=VIOLET, markersize=11)
        ax.axhline(0, color="black", linewidth=1)
        ax.text(3, -0.47, "true number", color=BLUE, ha="center")
        ax.set(ylim=(-0.5, 1.08), xlim=(0.45, 7.55), xticks=a, xlabel="Number of components", title=f"{words}: $Q^2$ is highest at {top + 1}")
        ax.grid(axis="y", color="#dddddd")
        print(f"  noise {noise}: R2 {r2.round(2).tolist()}, Q2 {q2.round(2).tolist()}")
    axes[0].legend(loc="lower right", frameon=False, ncols=2)
    save(fig, outdir / "Q2-and-noise.png")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    outdir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    for figure in (first_component, contributions, room, directions, noise_and_q2):
        figure(outdir)
