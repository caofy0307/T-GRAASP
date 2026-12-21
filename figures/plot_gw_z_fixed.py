#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Redraw the 1x4 paired-line plot with corrected GW(z, D2=-z@zT)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({'font.family': 'sans-serif',
                            'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                            'font.size': 11, 'axes.linewidth': 1.0,
                            'pdf.fonttype': 42, 'ps.fonttype': 42})
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

OUT = "/myproject/SGE2/ARVGA/two_panel_output/"
old = pd.read_csv(f"{OUT}/panelB_metrics_with_gw_z.csv")          # corr/kl_adj/wasserstein
fixed = pd.read_csv(f"{OUT}/panelB_metrics_with_gw_z_fixed.csv")  # corrected gw
fixed = fixed.rename(columns={"metric": "metric"})
old3 = old[old.metric != "gw"]
data = pd.concat([old3, fixed], ignore_index=True)

SAMPLES = [151507, 151508, 151509, 151673, 151674, 151675, 151676]
MAIN_METRICS = ["corr", "kl_adj", "wasserstein", "gw"]
MAIN_TITLES = {"corr": "Correlation", "kl_adj": "KL (adj)",
               "wasserstein": "Wasserstein (edge length)",
               "gw": "Gromov–Wasserstein (z, –z·zᵀ)"}
MAIN_DIR = {"corr": "greater", "kl_adj": "less", "wasserstein": "less", "gw": "less"}

fig, axes = plt.subplots(1, 4, figsize=(8.8, 4.95))
for ax, m in zip(axes, MAIN_METRICS):
    sub = data[data.metric == m]
    diffs = []
    for s in SAMPLES:
        r = sub[sub["sample"] == s]["real"].dropna().values
        sh = sub[sub["sample"] == s]["shuffle"].dropna().values
        rm, sm = np.mean(r), np.mean(sh)
        good = (rm > sm) if MAIN_DIR[m] == "greater" else (rm < sm)
        diffs.append(rm - sm)
        ax.plot([1, 2], [rm, sm], "-o",
                color="#009E73" if good else "#D55E00",
                alpha=0.85, linewidth=2.0, markersize=8, zorder=3,
                markeredgecolor="white", markeredgewidth=0.6)
    d = np.array(diffs) if MAIN_DIR[m] == "greater" else -np.array(diffs)
    p = wilcoxon(d, alternative="greater")[1] if len(d) >= 2 else np.nan
    nwin = int((d > 0).sum())
    pstr = f"paired P={p:.3f}" if not np.isnan(p) else ""
    ax.text(0.5, 0.97, f"{pstr}\n({nwin}/{len(d)} consistent)",
            transform=ax.transAxes, ha="center", va="top", fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    ax.set_xlim(0.6, 2.4)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Real", "Shuffle"], fontsize=12)
    ax.set_title(MAIN_TITLES[m], fontsize=12)
    ax.tick_params(labelsize=11)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.suptitle("Paired per-sample comparison (lines = samples)", fontsize=14)
fig.tight_layout(rect=[0, 0.02, 1, 0.93])
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig_B_main_paired_lines_with_gw_z_fixed.{ext}", dpi=200,
                bbox_inches="tight")
plt.close(fig)
print(f"saved: {OUT}/fig_B_main_paired_lines_with_gw_z_fixed.png/.pdf")

for m in MAIN_METRICS:
    sub = data[data.metric == m]
    sm = sub.groupby("sample")[["real", "shuffle"]].mean()
    diff = sm.real - sm.shuffle
    d = diff if MAIN_DIR[m] == "greater" else -diff
    p = wilcoxon(d.values, alternative="greater")[1] if len(d) >= 2 else np.nan
    print(f"{MAIN_TITLES[m]:32s} nwin={int((d>0).sum())}/{len(d)}  P={p:.3f}")
