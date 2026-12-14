"""Figures for the two notebooks."""

import matplotlib.pyplot as plt
import numpy as np

NAVY = "#183551"
GREEN = "#00766B"
BLUE = "#4168A0"
LIGHT = "#D4EDE7"


def clean(ax):
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.grid(axis="x", color="#E2E8EB", lw=.7)
    ax.tick_params(length=0, colors=NAVY, pad=6)
    ax.set_axisbelow(True)


def step_figure(p):
    """Plot the integral of the set size in two ways."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    clean(ax)
    clean(bx)
    edges = np.unique(np.r_[0., p, 1.])
    mid = (edges[:-1] + edges[1:]) / 2
    sets = [np.flatnonzero(p > x) + 1 for x in mid]
    sizes = [len(s) for s in sets]
    ax.stairs(sizes, edges, color=LIGHT, fill=True)
    ax.stairs(sizes, edges, color=GREEN, baseline=None, linewidth=2.3)
    for x, s in zip(mid, sets):
        ax.text(x, len(s) - .38, "{" + ", ".join(map(str, s)) + "}",
                ha="center", va="center", size=10, color=NAVY)
    ax.set(xticks=edges, xlim=(-.02, 1.02), yticks=range(5), ylim=(0, 4.4),
           xlabel="Test draw u")
    ax.set_title("Prediction set size", loc="left", color=NAVY, weight="bold", pad=12)
    y = np.arange(len(p))
    bx.barh(y, p, color=[BLUE if x < 1 else GREEN for x in p], height=.58)
    for yi, x in enumerate(p):
        bx.text(x - .03, yi, f"{x:.0%}", va="center", ha="right",
                color="white", weight="bold")
    bx.set(yticks=y, yticklabels=[f"Label {i+1}" for i in y], xlim=(0, 1.02),
           xticks=[0, .25, .5, .75, 1], xticklabels=["0", "25%", "50%", "75%", "100%"],
           xlabel="Share of draws that include the label")
    bx.invert_yaxis()
    bx.set_title("Inclusion by label", loc="left", color=NAVY, weight="bold", pad=12)
    return fig


def variance_figure(pairs):
    fig, ax = plt.subplots(figsize=(8.8, 3.1), layout="constrained")
    clean(ax)
    positions = np.arange(len(pairs))
    for offset, key, col, name in [(-.17, 1, BLUE, "One draw"), (.17, 2, GREEN, "Integrated")]:
        v = [row[key] for row in pairs]
        bars = ax.barh(positions + offset, v, height=.28, color=col, label=name)
        ax.bar_label(bars, fmt="%.4f", padding=5, color=NAVY, fontsize=9)
    ax.set(yticks=positions, yticklabels=[f"K = {x[0]}" for x in pairs],
           xlim=(0, 1.18 * max(max(row[1:]) for row in pairs)),
           xlabel="Sample variance across 1,000 run means")
    ax.invert_yaxis()
    ax.set_title("CV+ set size", loc="left", color=NAVY, weight="bold", pad=16)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False)
    return fig
