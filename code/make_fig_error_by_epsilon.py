"""Plot three-seed field and wall-Nu errors across contrast bins."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "论文" / "seed_bin_nu.json").read_text(encoding="utf-8"))
OUT = ROOT / "论文" / "figs" / "fig_error_by_epsilon.png"

BINS = list(DATA["bins"])
X = np.arange(len(BINS))
N = np.array([DATA["bins"][label]["n"] for label in BINS])
LABELS = [f"{label}\n(n={n})" for label, n in zip(BINS, N)]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.linewidth": 0.8,
    }
)

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), dpi=300)

series = [
    ("plain_rescaled", r"External $\varepsilon/\varepsilon_0$ scaling", "#d97924", "s", "--"),
    ("prior", "Field-loss prior", "#247a4b", "^", "-"),
    ("wall_flux", "Wall-flux prior", "#2c6fbb", "D", "-"),
]

for key, label, color, marker, linestyle in series:
    means = np.array(
        [
            DATA["bins"][bin_name][key]["channel_mean"]["mean"]
            / DATA["bins"][bin_name]["return_X"]["channel_mean"]
            for bin_name in BINS
        ]
    )
    lows = np.array(
        [
            DATA["bins"][bin_name][key]["channel_mean"]["min"]
            / DATA["bins"][bin_name]["return_X"]["channel_mean"]
            for bin_name in BINS
        ]
    )
    highs = np.array(
        [
            DATA["bins"][bin_name][key]["channel_mean"]["max"]
            / DATA["bins"][bin_name]["return_X"]["channel_mean"]
            for bin_name in BINS
        ]
    )
    axes[0].fill_between(X, lows, highs, color=color, alpha=0.12, linewidth=0)
    axes[0].plot(
        X,
        means,
        color=color,
        marker=marker,
        linestyle=linestyle,
        linewidth=1.4,
        markersize=4.5,
        label=label,
    )
axes[0].set_ylabel("Error relative to Return X")
axes[0].set_ylim(0.1, 0.4)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")

for key, label, color, marker, linestyle in series:
    means = 100 * np.array([DATA["bins"][bin_name][key]["nu_both"]["mean"] for bin_name in BINS])
    lows = 100 * np.array([DATA["bins"][bin_name][key]["nu_both"]["min"] for bin_name in BINS])
    highs = 100 * np.array([DATA["bins"][bin_name][key]["nu_both"]["max"] for bin_name in BINS])
    axes[1].fill_between(X, lows, highs, color=color, alpha=0.12, linewidth=0)
    axes[1].plot(
        X,
        means,
        color=color,
        marker=marker,
        linestyle=linestyle,
        linewidth=1.4,
        markersize=4.5,
        label=label,
    )
return_x = 100 * np.array([DATA["bins"][bin_name]["return_X"]["nu_both"] for bin_name in BINS])
axes[1].plot(
    X,
    return_x,
    color="#7f7f7f",
    marker="o",
    linestyle="-",
    linewidth=1.4,
    markersize=4.5,
    label="Return X",
)
axes[1].set_ylabel("Both-wall Nu error (%)")
axes[1].set_ylim(0, 5)
axes[1].legend(frameon=False, fontsize=8, loc="upper left")

for ax in axes:
    ax.axvline(2, color="#59636e", linewidth=0.8, linestyle=":")
    ax.set_xticks(X)
    ax.set_xticklabels(LABELS)
    ax.set_xlim(-0.25, 4.25)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.6, alpha=0.8)
    ax.tick_params(direction="out", length=3)
    ax.text(
        2.12,
        0.93,
        r"training contrast $\varepsilon_0=1.2$",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        fontsize=8,
        color="#3b4652",
        clip_on=True,
    )

axes[0].set_title("(a) Field error", loc="left", fontsize=10, weight="bold")
axes[1].set_title("(b) Wall heat transfer", loc="left", fontsize=10, weight="bold")

fig.text(0.5, 0.01, r"Temperature contrast $\varepsilon$", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.2)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(OUT)
