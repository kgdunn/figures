"""The inverted settings of each candidate when the sixty runs are measured again, 40 times.

Each panel holds one process factor, in coded units, with the studied range shaded. Top row: the
inversion solves for all four directions in the factors. Three of them move the predicted curve by
no more than noise does, so the settings scatter far outside the studied range. Bottom row: only the
one direction that the data determine is used, and the settings repeat.

Regenerates ``colour-inversion-stability.png``.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from colour_case_study import CONT, GROUND_TRUTH, build_design, curve_model, ground_truth_curve, invert_curve, simulate_curves

CANDIDATES = ["B", "C", "D", "E", "F"]
PALETTE = {"B": "#c0392b", "C": "#2e8b57", "D": "#8e44ad", "E": "#d68910", "F": "#17a2b8"}
LABELS = {"concentration": "Concentration", "co_solvent": "Co-solvent", "pH": "pH", "temperature": "Temperature"}
LIMIT = 8  # the axis of the top row; settings beyond it are counted in the corner

design = build_design()
truth = np.vstack([ground_truth_curve(r["compound"], [r[n] for n in CONT]) for _, r in design.design.iterrows()])
columns = simulate_curves(design).columns
rng = np.random.default_rng(7)
found = {None: [], 0.1: []}
for _ in range(40):
    measured = truth.copy()
    measured[:, 1:] += rng.normal(0, 0.03, (len(truth), 9))  # t0 is not used by the model
    row, beta = curve_model(design, pd.DataFrame(measured, columns=columns, index=design.design.index))
    for keep, settings in found.items():
        settings.append([invert_curve(row, beta, c, keep=keep) for c in CANDIDATES])

fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.6), sharex="row", sharey=True)
jitter = np.linspace(-0.28, 0.28, 40)
for axes_row, (keep, settings), limit in zip(axes, found.items(), (LIMIT, 1.6), strict=True):
    settings = np.array(settings)  # repeat, candidate, factor
    for j, (ax, name) in enumerate(zip(axes_row, CONT, strict=True)):
        ax.axvspan(-1, 1, color="#e8eef5", zorder=0)
        for i, c in enumerate(CANDIDATES):
            ax.scatter(settings[:, i, j], len(CANDIDATES) - 1 - i + jitter, s=12, color=PALETTE[c], alpha=0.75, lw=0)
        beyond = int((np.abs(settings[:, :, j]) > limit).sum())
        if beyond:
            ax.text(0.98, 0.02, f"{beyond} beyond {limit}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="0.35")
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-0.6, 4.6)
        ax.set_yticks(range(5), CANDIDATES[::-1])
        ax.grid(axis="x", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if keep is None:
            ax.set_title(LABELS[name], fontsize=11)
axes[0, 0].set_ylabel("All four directions", fontsize=11)
axes[1, 0].set_ylabel("One direction", fontsize=11)
fig.supxlabel("Setting that matches the reference [coded units; the studied range is shaded]", fontsize=11)
fig.tight_layout()
fig.savefig("colour-inversion-stability.png", dpi=200, facecolor="white")
print("inside the studied ranges:", {str(k): float((np.abs(np.array(v)) <= 1).all(axis=2).mean().round(3)) for k, v in found.items()})
