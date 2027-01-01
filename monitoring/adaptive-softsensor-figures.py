"""Generate the committed PNGs for the adaptive soft-sensor case study.

Mirrors the analysis in the pid-book page
``product-development-product-improvement/adaptive-soft-sensor.rst``: a static PLS
soft sensor drifts, monitoring statistics show that the process has moved, a bias
update and an adaptive PLS model correct the offset, the adaptation splits into a
preprocessing part and a kernel part, and the settings are chosen on samples before
the testing data. The page shows the equivalent Plotly code; the committed figures
are these matplotlib renderings.

- ``adaptive-softsensor-motivation.png``
- ``adaptive-softsensor-monitoring.png``
- ``adaptive-softsensor-payoff.png``
- ``adaptive-softsensor-decomposition.png``
- ``adaptive-softsensor-distance-roughness.png``
- ``adaptive-softsensor-sensitivity.png``

The adaptive models depend on the version of ``process_improve``: release 2.10.0
changed the meaning of ``forgetting_factor``. The script prints the numbers that the
page quotes, so that a redrawn figure can be compared with the text.

Usage::

    uv run --with process-improve --with matplotlib python adaptive-softsensor-figures.py [output_dir]

``output_dir`` defaults to this script's own directory (``monitoring/``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from process_improve.multivariate import AdaptivePLS

DATA_URL = "https://openmv.net/file/vapor-pressure.csv"
A = 3  # number of PLS components, used throughout
DARK_BLUE = "#1f3d7a"  # default line colour for all figures
ORANGE = "#c55a11"     # the "Testing data" divider and the kernel part
GREEN = "#2e6f3e"      # the static model in the payoff figure
GREY = "0.45"
plt.rcParams.update({
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 140,
    "axes.prop_cycle": mpl.cycler(color=[DARK_BLUE]),
})
XLABEL = "Time since start [months]"


def testing_divider(ax, x0: float, y: float, reach: float) -> None:
    """Orange dashed testing boundary: a right-pointing arrow starting on the line,
    with the 'Testing data' label centred above the arrow (not across it).
    """
    ax.axvline(x0, color=ORANGE, ls="--", lw=1.2)
    # horizontal arrow starting on the dashed line, pointing right
    ax.annotate("", xy=(x0 + reach, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
    # label centred above the arrow
    ax.annotate("Testing data", xy=(x0 + reach / 2, y), xytext=(0, 5),
                textcoords="offset points", color=ORANGE, fontsize=9,
                fontweight="bold", ha="center", va="bottom")


def score(errors: np.ndarray, samples: np.ndarray) -> list[float]:
    """The root-mean-square error, the bias and the variance, as the page reports them."""
    e = errors[samples]
    return [round(float(np.sqrt(np.mean(e**2))), 1), round(float(e.mean()), 1), round(float(e.var()))]


SETTINGS = {
    "forgetting_factor": 0.01, "gamma": 0.05, "lambda_center": 0.001, "alpha_scale": 0.012,
    "lambda_center_y": 0.25, "alpha_scale_y": 0.05,
}
SWEEPS = {
    "lambda_center": [0.0003, 0.001, 0.003, 0.01],
    "lambda_center_y": [0.06, 0.12, 0.25, 0.5],
    "forgetting_factor": [0.001, 0.01, 0.1],
}


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vp = pd.read_csv(DATA_URL)
    vp["month"] = vp["hours_elapsed"] / 730.5
    target = ["vapour_pressure_kpa"]
    tags = [c for c in vp.columns if c not in ("hours_elapsed", "month", *target, "current_estimator")]
    lab_rows = np.where(vp[target[0]].notna().to_numpy())[0]
    lab = vp.iloc[lab_rows].reset_index(drop=True)
    y_lab = lab[target[0]].to_numpy()
    n_train = len(lab) // 2
    training = np.arange(len(lab)) < n_train
    test_start = float(np.quantile(lab["month"], 0.60))
    testing = lab["month"].to_numpy() >= test_start
    before = ~training & ~testing & (y_lab < 95)  # without one laboratory value of 100 kPa

    x_rows = vp[tags].to_numpy()
    month, lab_month = vp["month"].to_numpy(), lab["month"].to_numpy()

    def stream(model, learn=None, y_update=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pred, t2, spe, overlap = (np.zeros(len(vp)) for _ in range(4))
        for i in range(len(vp)):
            if learn is None or learn[i]:
                y_row = None if (y_update is None or np.isnan(y_update[i])) else np.array([y_update[i]])
                out = model.update(x_rows[i], y_row=y_row, label=month[i])
                pred[i], t2[i], spe[i], overlap[i] = out.prediction[0], out.hotellings_t2, out.spe, out.distance
            else:
                pred[i] = model.predict(vp[tags].iloc[[i]]).to_numpy().ravel()[0]
                overlap[i] = overlap[i - 1] if i else model.n_components
        return pred, t2, spe, overlap

    static = AdaptivePLS(
        n_components=A, forgetting_factor=0, gamma=0, lambda_center=0, alpha_scale=0,
        lambda_center_y=0, alpha_scale_y=0, adaptive_spe_limit=False, conf_level=0.99,
    ).fit(lab.loc[training, tags], lab.loc[training, target])
    static_pred, static_t2, static_spe, _ = stream(static)
    # Both limits are fixed by the training data (every adaptation rate is zero);
    # the update() Bunch carries them, and one probe update is enough.
    probe = static.update(x_rows[0])
    t2_lim, spe_lim = float(probe.hotellings_t2_limit), float(probe.spe_limit)
    learn = static_spe < 2.5 * spe_lim

    def ewma_smooth(values, lam=0.35) -> np.ndarray:
        out = values.astype(float).copy()
        idx = np.where(~np.isnan(out))[0]
        for k in range(1, len(idx)):
            out[idx[k]] = lam * out[idx[k]] + (1 - lam) * out[idx[k - 1]]
        return out

    y_update = ewma_smooth(vp[target[0]].to_numpy())

    def run_adaptive(**changes) -> tuple[AdaptivePLS, np.ndarray, np.ndarray]:
        model = AdaptivePLS(n_components=A, conf_level=0.99, update_when_out_of_control=True,
                            **{**SETTINGS, **changes})
        model.fit(lab.loc[training, tags], lab.loc[training, target])
        pred, _, _, overlap = stream(model, learn=learn, y_update=y_update)
        return model, pred[lab_rows] - y_lab, overlap

    err_static = static_pred[lab_rows] - y_lab
    err_bias_update, bias = err_static.copy(), 0.0
    for k in range(n_train, len(err_static)):
        err_bias_update[k] = err_static[k] - bias
        bias = 0.8 * bias + 0.2 * err_static[k]
    adaptive, err_adaptive, overlap = run_adaptive()
    _, err_fast, overlap_fast = run_adaptive(forgetting_factor=0.1)
    for name, err in {"static": err_static, "bias update": err_bias_update, "adaptive": err_adaptive,
                      "adaptive, mu = 0.1": err_fast}.items():
        print(f"{name}: before {score(err, before)}, testing {score(err, testing)}")

    # Fig 1: motivation
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    ax.plot(lab_month, y_lab, ".", ms=4, color=GREY, label="Lab reference")
    ax.plot(month, static_pred, "-", lw=0.9, color=DARK_BLUE, label="Static PLS prediction")
    ax.set_ylim(15, 100)
    testing_divider(ax, test_start, 86, 5.0)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel("Vapour pressure [kPa]")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "adaptive-softsensor-motivation.png")
    plt.close(fig)

    # Fig 2: monitoring, with asterisks marking the lab-sample times
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.2, 4.2), sharex=True)
    a1.plot(month, static_t2, lw=0.5, color=DARK_BLUE)
    a1.axhline(t2_lim, color="k", lw=1)
    a1.plot(lab_month, np.full_like(lab_month, 30.0), "*", ms=5, color=ORANGE, label="Lab sample")
    a1.set_ylim(0, 3 * t2_lim)
    a1.set_ylabel("Hotelling's $T^2$")
    a1.set_title("99% limits", fontsize=10)
    # lift the single-entry legend just above the panel so it clears the lab-sample asterisks
    a1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2,
              fontsize=8, framealpha=0.9)
    a2.plot(month, static_spe, lw=0.5, color=DARK_BLUE)
    a2.axhline(spe_lim, color="k", lw=1)
    a2.plot(lab_month, np.full_like(lab_month, 20.0), "*", ms=5, color=ORANGE)
    a2.set_ylim(0, 3 * spe_lim)
    a2.set_ylabel("SPE")
    a2.set_xlabel(XLABEL)
    for a in (a1, a2):
        a.axvline(test_start, color="k", ls="--", lw=1)
    fig.tight_layout()
    fig.savefig(out_dir / "adaptive-softsensor-monitoring.png")
    plt.close(fig)

    # Fig 3: payoff (static squares, bias update diamonds, adaptive circles)
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.axhline(0, color="0.6", lw=0.8)
    for err, marker, colour, label in (
        (err_static, "s", GREEN, "Static PLS"),
        (err_bias_update, "D", ORANGE, "Static PLS, bias update"),
        (err_adaptive, "o", DARK_BLUE, "Adaptive PLS"),
    ):
        ax.plot(lab_month, err, marker, ms=4.2, color=colour, alpha=0.75, mec="white", mew=0.4, label=label)
    ax.set_ylim(-24, 24)
    testing_divider(ax, test_start, 19.5, 5.0)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel("Prediction error [kPa]")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "adaptive-softsensor-payoff.png")
    plt.close(fig)

    # Fig 4: adaptation decomposition (preprocessing and kernel parts, and how far each state moved)
    channels, shift = adaptive.prediction_channels_, adaptive.center_shift_
    median = channels[["preprocessing", "kernel"]].abs().median()
    print(f"median size: preprocessing {median['preprocessing']:.1f} kPa, kernel {median['kernel']:.1f} kPa")
    print(f"centre: {shift.iloc[-1]:.1f} in all, {shift.iloc[-1] / np.sqrt(len(tags)):.1f} per tag; "
          f"largest {shift.max():.1f}; overlap ends at {overlap[-1]:.1f}, mu = 0.1: {overlap_fast[-1]:.1f}")
    fig, (b1, b2) = plt.subplots(2, 1, figsize=(8.2, 5.0), sharex=True)
    b1.axhline(0, color="0.6", lw=0.8)
    b1.plot(channels.index, channels["preprocessing"], lw=0.8, color=DARK_BLUE, label="Preprocessing part")
    b1.plot(channels.index, channels["kernel"], lw=0.8, color=ORANGE, label="Kernel part")
    b1.set_ylim(-25, 25)
    b1.set_ylabel("Correction vs static [kPa]")
    b1.axvline(test_start, color=ORANGE, ls="--", lw=1.2)
    b1.legend(loc="upper left", fontsize=8, framealpha=0.9)
    b1.set_title("What drives the adaptation", fontsize=10)
    top = 1.25 * float(shift.max())
    testing_divider(b2, test_start, 0.86 * top, 4.0)
    ln1, = b2.plot(shift.index, shift, lw=1.0, color=DARK_BLUE, label="Centre migration (preprocessing)")
    b2.set_ylabel("Centre migration [training SD]", color=DARK_BLUE)
    b2.tick_params(axis="y", labelcolor=DARK_BLUE)
    b2.set_ylim(0, top)
    b2b = b2.twinx()
    ln2, = b2b.plot(adaptive.distance_.index, A - adaptive.distance_, lw=1.0, color=ORANGE,
                    label="Subspace rotation (kernel)")
    b2b.set_ylabel("Subspace rotation [components]", color=ORANGE)
    b2b.tick_params(axis="y", labelcolor=ORANGE)
    b2b.set_ylim(0, A)
    b2b.grid(visible=False)
    b2.set_xlabel(XLABEL)
    b2.legend(handles=[ln1, ln2], loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "adaptive-softsensor-decomposition.png")
    plt.close(fig)

    # Fig 5: the subspace overlap, at the chosen rate and at a ten times larger one
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    ax.plot(month, overlap_fast, lw=0.7, color=ORANGE, label="\u03bc = 0.10")
    ax.plot(month, overlap, lw=0.9, color=DARK_BLUE, label="\u03bc = 0.01")
    ax.axhline(A, color="0.6", ls=":", lw=1)
    ax.axvline(test_start, color=ORANGE, ls="--", lw=1.2)
    ax.set_ylim(0.8, 3.1)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel("Subspace overlap [components]")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "adaptive-softsensor-distance-roughness.png")
    plt.close(fig)

    # Fig 6: each adaptation rate around its chosen value, on the samples before the testing data
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    known = {("forgetting_factor", 0.1): err_fast}
    for ax, (name, values) in zip(axes, SWEEPS.items(), strict=True):
        rmsep = []
        for value in values:
            err = err_adaptive if value == SETTINGS[name] else known.get((name, value))
            rmsep.append(score(run_adaptive(**{name: value})[1] if err is None else err, before)[0])
        print(name, dict(zip(values, rmsep, strict=True)))
        ax.plot(values, rmsep, "o-", color=DARK_BLUE, lw=1.5)
        ax.axvline(SETTINGS[name], color=ORANGE, ls=":", lw=1.6)
        ax.set_xscale("log")
        ax.set_xticks(values, [str(value) for value in values])
        ax.minorticks_off()
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Value")
    axes[0].set_ylabel("RMSEP [kPa]")
    fig.tight_layout()
    fig.savefig(out_dir / "adaptive-softsensor-sensitivity.png")
    plt.close(fig)
    print(f"wrote 6 figures to {out_dir}")


if __name__ == "__main__":
    default = Path(__file__).resolve().parent
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
