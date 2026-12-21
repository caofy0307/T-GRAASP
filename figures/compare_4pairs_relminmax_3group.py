#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Side-by-side comparison of 4 gene pairs using the relminmax co-expression score (3-group version)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
                            "font.size":10, "pdf.fonttype":42, "ps.fonttype":42})
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import mannwhitneyu

DATA = "/myproject/soft_final/T-GRAASP/T-GRAASP/data"
DATA_SP = "/myproject/soft_final/T-GRAASP/T-GRAASP/data_spatial/gbm"
FIG  = "/myproject/soft_final/tgraasp_kit/runs_v3_pc2/figures"
OUT  = f"{FIG}/compare_4pairs_relminmax_3group"
PAIRS = [("IGFBP5", "SPP1"), ("SPP1", "VEGFA"), ("VEGFA", "CD44"), ("HSPA5", "PGK1")]
CMAP_BASE = LinearSegmentedColormap.from_list("gbm_deep_red", ["#FBDCC8", "#C14B3A", "#7A1010"])
UNDER = "#E0E0E0"
VMIN, VMAX = 0.01, 0.65

MES, SPP1_TAM = 13, 5
C_MES, C_TAM, C_LO = "#E8830C", "#4E79A7", "#B8B8B8"


def cliffs_delta(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return ((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b))


def mw(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return mannwhitneyu(a, b, alternative="two-sided")[1]


def rel_matrix(raw):
    log_ct = np.log1p(raw)
    gmin = log_ct.min(axis=1, keepdims=True); gmax = log_ct.max(axis=1, keepdims=True)
    rng = gmax - gmin
    rel = np.zeros_like(log_ct); nz = (rng[:, 0] > 0)
    rel[nz] = (log_ct[nz] - gmin[nz]) / rng[nz]
    return rel


def load(S):
    cnt = pd.read_csv(f"{DATA}/{S}_sp_counts.txt", sep=r"\s+", index_col=0)
    cnt.index = [str(g).strip().strip('"').strip("'").upper() for g in cnt.index]
    meta = pd.read_csv(f"{DATA}/{S}_meta_sp.txt", sep=r"\s+", index_col=0)
    pos = pd.read_csv(f"{DATA_SP}/{S}_position_sp.txt", sep=r"\s+", index_col=0)
    cnt.columns = [str(c).strip().strip('"').strip("'").replace(".", "-") for c in cnt.columns]
    common = [c for c in cnt.columns if c in pos.index and c in meta.index]
    cnt = cnt[common]; pos = pos.loc[common]; meta = meta.loc[common]
    cl = meta["integrated_snn_res.0.4"].astype(int).values
    raw = cnt.values.astype(float)
    rel = rel_matrix(raw)
    g2i = {g: i for i, g in enumerate(cnt.index)}
    x = -1.6 * pos.iloc[:, 0].to_numpy(float)
    y = -1.0 * pos.iloc[:, 1].to_numpy(float)
    return cl, raw, rel, g2i, x, y


def score_pair(pair, rel, g2i):
    ga, gb = pair
    return np.log1p(rel[g2i[ga]] * rel[g2i[gb]])


def style_axis(ax):
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(""); ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("black"); sp.set_linewidth(0.6)


def draw_spatial(ax, x, y, s):
    order = np.argsort(s, kind="stable")
    cmap = CMAP_BASE.copy(); cmap.set_under(UNDER)
    sc = ax.scatter(x[order], y[order], c=s[order], s=5.0, cmap=cmap, vmin=VMIN, vmax=VMAX,
                    linewidths=0, marker="o", rasterized=True)
    ax.set_aspect("equal", adjustable="datalim")
    style_axis(ax)
    return sc


def draw_box(ax, data):
    ax.set_ylim(0, VMAX * 1.18)
    bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.0),
                    whiskerprops=dict(color="0.4", lw=0.8), capprops=dict(color="0.4", lw=0.8))
    for bx, c_ in zip(bp["boxes"], [C_MES, C_TAM, C_LO]):
        bx.set_facecolor(c_); bx.set_alpha(0.85)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["MES-like GBM", "SPP1+ TAM", "Other"], fontsize=9, rotation=30, ha="right")
    ax.set_xlim(0.4, 3.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9, width=0.6, length=2)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    pM, pT = mw(data[0], data[2]), mw(data[1], data[2])
    dM, dT = cliffs_delta(data[0], data[2]), cliffs_delta(data[1], data[2])
    ax.text(1, 0.97, f"P={pM:.1e}\nδ={dM:+.2f}", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, linespacing=1.1)
    ax.text(2, 0.97, f"P={pT:.1e}\nδ={dT:+.2f}", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, linespacing=1.1)


os.makedirs(OUT, exist_ok=True)
data = {S: load(S) for S in ["P1", "P2"]}
groups = [
    ("MES", lambda c: c == MES),
    ("SPP1+ TAM", lambda c: c == SPP1_TAM),
    ("Other", lambda c: (c != MES) & (c != SPP1_TAM)),
]

fig, axes = plt.subplots(4, 4, figsize=(15, 12))
for r, pair in enumerate(PAIRS):
    for s_i, S in enumerate(["P1", "P2"]):
        cl, raw, rel, g2i, x, y = data[S]
        s = score_pair(pair, rel, g2i)
        # spatial
        sc = draw_spatial(axes[r, s_i], x, y, s)
        cbar = fig.colorbar(sc, ax=axes[r, s_i], fraction=0.032, pad=0.02, aspect=16, extend="min", extendfrac=0.06)
        cbar.set_ticks([0.1, 0.35, 0.6]); cbar.ax.tick_params(labelsize=8, width=0.5, length=1.5, pad=1.5); cbar.outline.set_linewidth(0.5)
        # boxplot (detected-only, 3 groups)
        det = (raw[g2i[pair[0]]] > 0) & (raw[g2i[pair[1]]] > 0)
        d = [s[g(cl) & det] for _, g in groups]
        draw_box(axes[r, s_i + 2], d)
    axes[r, 0].set_ylabel(f"{pair[0]}–{pair[1]}", fontsize=14, rotation=0, ha="right", va="center", labelpad=10)

for c, t in enumerate(["Spatial P1", "Spatial P2", "Boxplot P1", "Boxplot P2"]):
    axes[0, c].set_title(t, fontsize=13, pad=8)
fig.text(0.5, 0.995, "relminmax  log1p[rel(A)×rel(B)]  (3 groups, grey = not co-detected)", ha="center", fontsize=13, fontweight="bold")
fig.subplots_adjust(left=0.11, right=0.975, bottom=0.06, top=0.94, wspace=0.32, hspace=0.32)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/compare_4pairs_relminmax_3group.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}/compare_4pairs_relminmax_3group.png/.pdf")
