#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Spatial co-expression map (per-gene min-max of log1p)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

matplotlib.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
                            "font.size":9, "pdf.fonttype":42, "ps.fonttype":42,
                            "savefig.facecolor":"white"})

DATA = "/myproject/soft_final/T-GRAASP/T-GRAASP/data"
DATA_SP = "/myproject/soft_final/T-GRAASP/T-GRAASP/data_spatial/gbm"
FIG  = "/myproject/soft_final/tgraasp_kit/runs_v3_pc2/figures"
OUT  = f"{FIG}/spatial_pair_relminmax"
PAIRS = [("SPP1", "VEGFA"), ("VEGFA", "CD44"), ("HSPA5", "PGK1")]
CMAP = LinearSegmentedColormap.from_list("gbm_deep_red", ["#FBDCC8", "#C14B3A", "#7A1010"])


def rel_matrix(raw):
    """genes x spots -> per-gene min-max of log1p, each gene normalized to [0,1]."""
    log_ct = np.log1p(raw)
    gmin = log_ct.min(axis=1, keepdims=True)
    gmax = log_ct.max(axis=1, keepdims=True)
    rng = gmax - gmin
    rel = np.zeros_like(log_ct)
    nz = (rng[:, 0] > 0)                       # guard for constant genes (all-zero / all-identical) -> all 0
    rel[nz] = (log_ct[nz] - gmin[nz]) / rng[nz]
    return rel


def load(S):
    cnt = pd.read_csv(f"{DATA}/{S}_sp_counts.txt", sep=r"\s+", index_col=0)
    cnt.index = [str(g).strip().strip('"').strip("'").upper() for g in cnt.index]
    pos = pd.read_csv(f"{DATA_SP}/{S}_position_sp.txt", sep=r"\s+", index_col=0)
    cnt.columns = [str(c).strip().strip('"').strip("'").replace(".", "-") for c in cnt.columns]
    common = [c for c in cnt.columns if c in pos.index]
    cnt = cnt[common]; pos = pos.loc[common]
    raw = cnt.values.astype(float)
    rel = rel_matrix(raw)
    g2i = {g: i for i, g in enumerate(cnt.index)}
    row = pos.iloc[:, 0].to_numpy(float)
    col = pos.iloc[:, 1].to_numpy(float)
    x = -1.6 * row
    y = -1.0 * col
    df = pd.DataFrame({"x": x, "y": y})
    for ga, gb in PAIRS:
        a, b = g2i[ga], g2i[gb]
        df[f"{ga}-{gb}"] = np.log1p(rel[a] * rel[b])
    return df


def style_axis(ax):
    ax.set_box_aspect(1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(""); ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("black"); sp.set_linewidth(0.8)


def draw_panel(fig, ax, df, pair, vmax, show_title=True):
    ga, gb = pair
    score = df[f"{ga}-{gb}"].to_numpy(float)
    order = np.argsort(score, kind="stable")
    sc = ax.scatter(df["x"].to_numpy()[order], df["y"].to_numpy()[order], c=score[order],
                    s=3.0, cmap=CMAP, vmin=0.0, vmax=vmax, linewidths=0, marker="o", rasterized=True)
    style_axis(ax)
    if show_title:
        ax.set_title(f"{ga}–{gb}", pad=5)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.038, pad=0.025, aspect=24)
    cbar.set_label("log1p[rel(A)×rel(B)]", fontsize=8, labelpad=4)
    cbar.locator = MaxNLocator(nbins=4); cbar.update_ticks()
    cbar.ax.tick_params(labelsize=7, width=0.6, length=2, pad=2)
    cbar.outline.set_linewidth(0.6)


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{stem}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


os.makedirs(OUT, exist_ok=True)
all_data = {}
all_scores = []
for S in ["P1", "P2"]:
    df = load(S)
    all_data[S] = df
    all_scores.append(df[[f"{ga}-{gb}" for ga, gb in PAIRS]].to_numpy())

VMAX = float(np.ceil(np.max(np.concatenate(all_scores)) * 10) / 10)
print(f"global max log1p[rel(A)×rel(B)] = {np.max(np.concatenate(all_scores)):.3f}  ->  vmax = {VMAX}")

for S in ["P1", "P2"]:
    df = all_data[S]
    df.to_csv(f"{OUT}/{S}_spot_relminmax_scores.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.05))
    for ax, pair in zip(axes, PAIRS):
        draw_panel(fig, ax, df, pair, VMAX)
    fig.suptitle(S, x=0.012, y=0.98, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.035, top=0.88, wspace=0.25)
    save(fig, f"{S}_spatial_relminmax")
    print(f"{S}: {len(df)} spots plotted")

# combined 2x3
fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.1))
for r, (S, df) in enumerate(all_data.items()):
    for c, pair in enumerate(PAIRS):
        draw_panel(fig, axes[r, c], df, pair, VMAX, show_title=(r == 0))
    fig.text(0.015, 0.70 if r == 0 else 0.29, S, ha="left", va="center", fontsize=13, fontweight="bold")
fig.subplots_adjust(left=0.06, right=0.985, bottom=0.035, top=0.94, wspace=0.25, hspace=0.24)
save(fig, "GBM_P1_P2_spatial_relminmax")
print(f"saved to {OUT}")
