"""The settings of concentration and pH at which each candidate comes closest to the reference.

The co-solvent and the temperature, which are hard to change, stay at their centre. The factors move
the predicted curve in one direction only, so the matching settings of a candidate form a line.

Regenerates ``colour-operating-window.png``.
"""

import matplotlib.pyplot as plt
import numpy as np

from colour_case_study import CONT, build_design, coded_to_real, curve_model, invert_curve, simulate_curves

CANDIDATES = ["B", "C", "D", "E", "F"]
PALETTE = {"B": "#c0392b", "C": "#2e8b57", "D": "#8e44ad", "E": "#d68910", "F": "#17a2b8"}

design = build_design()
row, beta = curve_model(design, simulate_curves(design))
goal = row("A", np.zeros(4)) @ beta

fig, ax = plt.subplots(figsize=(7.2, 5.4))
for c in CANDIDATES:
    centre = row(c, np.zeros(4))
    steps = (np.array([row(c, unit) - centre for unit in np.eye(4)]) @ beta).T
    u, s, vt = np.linalg.svd(steps, full_matrices=False)
    move = u[:, 0] @ (goal - centre @ beta) / s[0]
    pH = np.linspace(-1, 1, 400)
    concentration = (move - vt[0, 2] * pH) / vt[0, 0]
    inside = np.abs(concentration) <= 1
    real = coded_to_real([concentration[inside], 0, pH[inside], 0])
    ax.plot(real["pH"], real["concentration"], color=PALETTE[c], lw=2.4)
    ax.annotate(c, (real["pH"][-1], real["concentration"][-1]), xytext=(7, 0), textcoords="offset points", color=PALETTE[c], fontsize=13, fontweight="bold", va="center")
    k = int(np.argmin(real["concentration"]))
    ax.scatter(real["pH"][k], real["concentration"][k], s=60, facecolor="white", edgecolor=PALETTE[c], lw=2, zorder=4, clip_on=False)
ax.scatter(5.5, 5.0, s=170, marker="*", color="black", zorder=5)
ax.annotate("A, the reference", (5.5, 5.0), xytext=(12, -14), textcoords="offset points", ha="left", fontsize=10.5)
ax.set_xlim(*CONT["pH"][:2])
ax.set_ylim(*CONT["concentration"][:2])
ax.set_xlabel("pH", fontsize=11)
ax.set_ylabel("Concentration [µmol/L]", fontsize=11)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("colour-operating-window.png", dpi=200, facecolor="white")
