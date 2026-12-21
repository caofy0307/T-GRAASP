#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2x2 paired-line plot: Spearman / KL / MI / GW (exp kernel)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                            "font.size":12,"axes.linewidth":2.0,"pdf.fonttype":42,"ps.fonttype":42})
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

S=[151507,151508,151509,151510,151673,151674,151675,151676]
M = {
 "corr":   {"title":"Spearman (block)","dir":"greater",151507:(0.408,0.218),151508:(0.331,0.275),151509:(0.622,0.297),151510:(0.599,0.412),151673:(0.387,0.329),151674:(0.425,0.315),151675:(0.444,0.416),151676:(0.396,0.358)},
 "kl":     {"title":"KL divergence","dir":"less",151507:(3.913,4.187),151508:(4.001,4.175),151509:(3.919,4.199),151510:(6.272,6.598),151673:(3.580,3.876),151674:(3.620,3.908),151675:(3.661,3.935),151676:(3.638,3.899)},
 "mi":     {"title":"Mutual information","dir":"greater",151507:(0.0675,0.0278),151508:(0.0680,0.0297),151509:(0.0611,0.0271),151510:(0.0796,0.0319),151673:(0.2707,0.1437),151674:(0.2442,0.0964),151675:(0.1659,0.0810),151676:(0.1484,0.0693)},
 "gw_exp": {"title":"Gromov Wasserstein","dir":"less",151507:(0.2423,0.3180),151508:(0.2942,0.3092),151509:(0.3554,0.3818),151510:(0.1856,0.2097),151673:(0.3028,0.4020),151674:(0.3304,0.3379),151675:(0.2657,0.2924),151676:(0.2287,0.2674)},
}
ORDER=["corr","kl","mi","gw_exp"]

fig,axes=plt.subplots(2,2,figsize=(8,6))
for ax,m in zip(axes.flat,ORDER):
    ax.set_box_aspect(3/4)   # width:height = 4:3 (landscape)
    meta=M[m]; diffs=[]
    for s in S:
        rm,sm=meta[s]; good=(rm>sm) if meta["dir"]=="greater" else (rm<sm)
        diffs.append(rm-sm)
        ax.plot([1,2],[rm,sm],"-o",color="#009E73" if good else "#D55E00",
                alpha=0.85,lw=2,markersize=10,markeredgecolor="white",markeredgewidth=0.6,zorder=3)
    d=np.array(diffs) if meta["dir"]=="greater" else -np.array(diffs)
    p=wilcoxon(d,alternative="greater")[1] if len(d)>=2 else np.nan
    ax.text(0.5,0.97,f"P={p:.3f}",transform=ax.transAxes,ha="center",va="top",
            fontsize=18,bbox=dict(facecolor="white",edgecolor="none",alpha=0.8))
    ax.set_xlim(0.6,2.4); ax.set_xticks([1,2]); ax.set_xticklabels(["Real","Shuffle"],fontsize=19)
    ax.set_title(meta["title"],fontsize=20)
    ax.tick_params(labelsize=18)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y",linestyle="--",alpha=0.4)
fig.suptitle("Paired per-sample comparison (lines = samples)",fontsize=21)
fig.tight_layout(rect=[0,0.02,1,0.95])
for ext in ("png","pdf"):
    fig.savefig(f"/myproject/SGE2/ARVGA/two_panel_output/fig_2x2_metrics_8slices.{ext}",dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved: /myproject/SGE2/ARVGA/two_panel_output/fig_2x2_metrics.png/.pdf")
for m in ORDER:
    meta=M[m]; diffs=[meta[s][0]-meta[s][1] for s in S]
    d=np.array(diffs) if meta["dir"]=="greater" else -np.array(diffs)
    p=wilcoxon(d,alternative="greater")[1] if len(d)>=2 else np.nan
    print(f"{meta['title']:20s} nwin={int((d>0).sum())}/7  P={p:.3f}")
