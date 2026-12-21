#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-layer co-expression boxplots with fold-change annotation (FC = median of top layer / mean of other medians)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                            "font.size": 11, "pdf.fonttype": 42, "ps.fonttype": 42})
import matplotlib.pyplot as plt

RAW = "/myproject/SGE2/raw"
OUT = "/myproject/SGE2/ARVGA"
PAIRS = [("MBP", "PLP1"), ("NRGN", "PCP4"), ("SYT1", "NEFL"), ("SNAP25", "CCK"), ("PTN", "NCL"), ("PTN", "SDC3")]
LAYER_ORDER = [0, 1, 2, 3, 4, 5, 6]


def load():
    cnt = pd.read_csv(f"{RAW}/151676_hvg_counts.txt", sep=r"\s+", header=0, index_col=0)
    cnt.index = [str(g).strip().strip('"') for g in cnt.index]
    tr = pd.read_csv(f"{RAW}/151676_truth.txt", sep=r"\s+", header=0)
    tr.columns = [str(c).strip().strip('"') for c in tr.columns]
    layer = tr["layer"].astype(float).values
    bc = [str(c).strip().strip('"') for c in cnt.columns]
    tb = [str(b).strip().strip('"') for b in tr["barcode"]]
    idx = [bc.index(b) for b in tb if b in bc]
    return cnt, layer, idx, bc, tb


def fc_value(W, layer):
    """FC = median(W) of the top layer / mean of median(W) over the other layers;
    if the top layer median is 0 (sparse gene pair), fall back to mean(W) in the same way."""
    df = pd.DataFrame({"layer": layer, "W": W})
    df = df[df.layer.isin(LAYER_ORDER)]
    med = df.groupby("layer")["W"].median()
    mean = df.groupby("layer")["W"].mean()
    top = med.idxmax()
    if med[top] > 0:
        fc = med[top] / med.drop(top).mean()
    else:
        top_m = mean.idxmax()
        fc = mean[top_m] / mean.drop(top_m).mean()
    return fc, med


def main():
    cnt, layer, idx, bc, tb = load()
    g2i = {g: i for i, g in enumerate(cnt.index)}

    fig, axes = plt.subplots(1, len(PAIRS), figsize=(4.0 * len(PAIRS), 3.8))
    for ax, (g1, g2) in zip(axes, PAIRS):
        a, b = g2i[g1], g2i[g2]
        x1 = cnt.iloc[a].values.astype(float)[idx]
        x2 = cnt.iloc[b].values.astype(float)[idx]
        W = x1 * x2
        fc, med = fc_value(W, layer)

        data = []
        for l in LAYER_ORDER:
            data.append(np.log1p(W[layer == l]))
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.2),
                        whiskerprops=dict(color="0.4"), capprops=dict(color="0.4"))
        for box in bp["boxes"]:
            box.set_facecolor("#4E79A7"); box.set_alpha(0.75)

        ax.set_xticks(range(1, len(LAYER_ORDER) + 1))
        ax.set_xticklabels([f"L{l}" for l in LAYER_ORDER], fontsize=9)
        ax.set_title(f"{g1}–{g2}", fontsize=13, pad=18)
        ax.text(0.5, 1.02, f"FC = {fc:.1f}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=11, color="#C14B3A", fontweight="bold")
        ax.set_xlim(0.4, len(LAYER_ORDER) + 0.6)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        print(f"{g1}-{g2}: FC = {fc:.2f}  (top layer median W = {med.max():.0f})")

    axes[0].set_ylabel("log1p(W)  (W = counts[g1] × counts[g2])", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/dlpfc_151676_pair_box_final_fc.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT}/dlpfc_151676_pair_box_final_fc.png/.pdf")


if __name__ == "__main__":
    main()
