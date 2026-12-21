#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metric real-vs-shuffle boxplots (box + jitter points)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family": "sans-serif",
                            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                            "font.size": 10, "axes.linewidth": 1.0,
                            "pdf.fonttype": 42, "ps.fonttype": 42})
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

OUT = "/myproject/SGE2/ARVGA/two_panel_output/"
SEED = 42

S = [151507, 151508, 151509, 151673, 151674, 151675, 151676]

# Per metric: (title, direction, {sample: (real, shuffle)})
M6 = {
    "corr": {"title": "Spearman (block)", "dir": "greater", 151507: (0.408, 0.218), 151508: (0.331, 0.275), 151509: (0.622, 0.297), 151673: (0.387, 0.329), 151674: (0.425, 0.315), 151675: (0.444, 0.416), 151676: (0.396, 0.358)},
    "kl": {"title": "KL divergence", "dir": "less", 151507: (3.913, 4.187), 151508: (4.001, 4.175), 151509: (3.919, 4.199), 151673: (3.580, 3.876), 151674: (3.620, 3.908), 151675: (3.661, 3.935), 151676: (3.638, 3.899)},
    "wass": {"title": "Wasserstein (edge len)", "dir": "less", 151507: (4029.7, 4197.5), 151508: (4154.1, 4235.4), 151509: (4285.1, 4451.2), 151673: (3511.2, 3777.7), 151674: (3518.7, 3774.5), 151675: (3544.3, 3810.9), 151676: (3468.8, 3694.9)},
    "mi": {"title": "Mutual information", "dir": "greater", 151507: (0.0675, 0.0278), 151508: (0.0680, 0.0297), 151509: (0.0611, 0.0271), 151673: (0.2707, 0.1437), 151674: (0.2442, 0.0964), 151675: (0.1659, 0.0810), 151676: (0.1484, 0.0693)},
    "gw_minusS": {"title": "GW (−Z·Zᵀ)", "dir": "less", 151507: (0.321, 0.329), 151508: (0.305, 0.352), 151509: (0.381, 0.387), 151673: (0.348, 0.371), 151674: (0.384, 0.387), 151675: (0.351, 0.465), 151676: (0.333, 0.422)},
    "gw_exp": {"title": "GW (exp kernel)", "dir": "less", 151507: (0.2423, 0.3180), 151508: (0.2942, 0.3092), 151509: (0.3554, 0.3818), 151673: (0.3028, 0.4020), 151674: (0.3304, 0.3379), 151675: (0.2657, 0.2924), 151676: (0.2287, 0.2674)},
}
ORDER6 = ["corr", "kl", "wass", "mi", "gw_minusS", "gw_exp"]

# The 4 metrics used for the 2×2 layout
ORDER4 = ["corr", "kl", "mi", "gw_exp"]
TITLE4 = {"corr": "Spearman (block)", "kl": "KL divergence",
          "mi": "Mutual information", "gw_exp": "Gromov Wasserstein"}

C_REAL = "#0072B2"
C_SHUFFLE = "#999999"


def paired_p(meta):
    real = np.array([meta[s][0] for s in S], dtype=float)
    shuf = np.array([meta[s][1] for s in S], dtype=float)
    d = real - shuf
    if meta["dir"] == "greater":
        w = wilcoxon(d, alternative="greater").pvalue
        nwin = int((d > 0).sum())
    elif meta["dir"] == "less":
        w = wilcoxon(d, alternative="less").pvalue
        nwin = int((d < 0).sum())
    else:
        w = wilcoxon(d, alternative="two-sided").pvalue
        nwin = int((d != 0).sum())
    return real, shuf, w, nwin


def draw_one(ax, real, shuf, p, nwin, title):
    rng = np.random.default_rng(SEED)
    bp = ax.boxplot([real, shuf], positions=[1, 2], widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.3),
                    boxprops=dict(linewidth=1.1),
                    whiskerprops=dict(linewidth=1.0),
                    capprops=dict(linewidth=1.0),
                    flierprops=dict(marker="o", markersize=3, markerfacecolor="black",
                                    markeredgecolor="none", alpha=0.4),
                    showfliers=False)
    for patch, c in zip(bp["boxes"], [C_REAL, C_SHUFFLE]):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for pos, vals in zip([1, 2], [real, shuf]):
        jit = (rng.random(len(vals)) - 0.5) * 0.25
        ax.scatter(pos + jit, vals, s=22, c="black", alpha=0.55, linewidths=0, zorder=3)

    pshow = f"P={p:.3f}" if not np.isnan(p) else ""
    ax.text(0.5, 0.97, f"{pshow}\n({nwin}/{len(real)} consistent)",
            transform=ax.transAxes, ha="center", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Real", "Shuffle"], fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0.5, 2.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


# ============ 1×6 ============
fig, axes = plt.subplots(1, 6, figsize=(15, 4.6))
for ax, m in zip(axes, ORDER6):
    real, shuf, p, nwin = paired_p(M6[m])
    draw_one(ax, real, shuf, p, nwin, M6[m]["title"])
axes[0].set_ylabel("metric value", fontsize=10)
fig.suptitle("Real vs Shuffle (box + points, each point = one sample, n=7)", fontsize=12)
fig.tight_layout(rect=[0, 0.02, 1, 0.93])
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig_6metrics_boxpoints.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)

# ============ 2×2 ============
fig, axes = plt.subplots(2, 2, figsize=(8, 6))
for ax, m in zip(axes.flat, ORDER4):
    real, shuf, p, nwin = paired_p(M6[m])
    draw_one(ax, real, shuf, p, nwin, TITLE4[m])
fig.suptitle("Real vs Shuffle (box + points, each point = one sample, n=7)", fontsize=14)
fig.tight_layout(rect=[0, 0.02, 1, 0.95])
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig_2x2_boxpoints.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)

print("saved: fig_6metrics_boxpoints.png/.pdf, fig_2x2_boxpoints.png/.pdf")
for m in ORDER6:
    real, shuf, p, nwin = paired_p(M6[m])
    print(f"  {M6[m]['title']:<24s} nwin={nwin}/7  P={p:.3f}")
