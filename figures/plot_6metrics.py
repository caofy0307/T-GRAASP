#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1x6 paired-line plot: Spearman / KL / Wasserstein / MI / GW(-S) / GW(exp)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                            "font.size":10,"axes.linewidth":1.0,"pdf.fonttype":42,"ps.fonttype":42})
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

S=[151507,151508,151509,151673,151674,151675,151676]
M = {
 "corr":      {"title":"Spearman (block)","dir":"greater",151507:(0.408,0.218),151508:(0.331,0.275),151509:(0.622,0.297),151673:(0.387,0.329),151674:(0.425,0.315),151675:(0.444,0.416),151676:(0.396,0.358)},
 "kl":        {"title":"KL divergence","dir":"less",151507:(3.913,4.187),151508:(4.001,4.175),151509:(3.919,4.199),151673:(3.580,3.876),151674:(3.620,3.908),151675:(3.661,3.935),151676:(3.638,3.899)},
 "wass":      {"title":"Wasserstein (edge len)","dir":"less",151507:(4029.7,4197.5),151508:(4154.1,4235.4),151509:(4285.1,4451.2),151673:(3511.2,3777.7),151674:(3518.7,3774.5),151675:(3544.3,3810.9),151676:(3468.8,3694.9)},
 "mi":        {"title":"Mutual information","dir":"greater",151507:(0.0675,0.0278),151508:(0.0680,0.0297),151509:(0.0611,0.0271),151673:(0.2707,0.1437),151674:(0.2442,0.0964),151675:(0.1659,0.0810),151676:(0.1484,0.0693)},
 "gw_minusS": {"title":"GW (−Z·Zᵀ)","dir":"less",151507:(0.321,0.329),151508:(0.305,0.352),151509:(0.381,0.387),151673:(0.348,0.371),151674:(0.384,0.387),151675:(0.351,0.465),151676:(0.333,0.422)},
 "gw_exp":    {"title":"GW (exp kernel)","dir":"less",151507:(0.2423,0.3180),151508:(0.2942,0.3092),151509:(0.3554,0.3818),151673:(0.3028,0.4020),151674:(0.3304,0.3379),151675:(0.2657,0.2924),151676:(0.2287,0.2674)},
}
ORDER=["corr","kl","wass","mi","gw_minusS","gw_exp"]

fig,axes=plt.subplots(1,6,figsize=(15,4.6))
for ax,m in zip(axes,ORDER):
    meta=M[m]; diffs=[]
    for s in S:
        rm,sm=meta[s]; good=(rm>sm) if meta["dir"]=="greater" else (rm<sm)
        diffs.append(rm-sm)
        ax.plot([1,2],[rm,sm],"-o",color="#009E73" if good else "#D55E00",
                alpha=0.85,lw=2,markersize=6,markeredgecolor="white",markeredgewidth=0.5,zorder=3)
    d=np.array(diffs) if meta["dir"]=="greater" else -np.array(diffs)
    p=wilcoxon(d,alternative="greater")[1] if len(d)>=2 else np.nan
    nwin=int((d>0).sum())
    ax.text(0.5,0.97,f"P={p:.3f}\n({nwin}/7)",transform=ax.transAxes,ha="center",va="top",
            fontsize=9,bbox=dict(facecolor="white",edgecolor="none",alpha=0.8))
    ax.set_xlim(0.6,2.4); ax.set_xticks([1,2]); ax.set_xticklabels(["Real","Shuffle"],fontsize=10)
    ax.set_title(meta["title"],fontsize=10)
    ax.tick_params(labelsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y",linestyle="--",alpha=0.4)
axes[0].set_ylabel("metric value",fontsize=10)
fig.suptitle("Paired per-sample comparison (lines = samples)",fontsize=12)
fig.tight_layout(rect=[0,0.02,1,0.93])
for ext in ("png","pdf"):
    fig.savefig(f"/myproject/SGE2/ARVGA/two_panel_output/fig_6metrics_paired_lines.{ext}",dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved: /myproject/SGE2/ARVGA/two_panel_output/fig_6metrics_paired_lines.png/.pdf")
for m in ORDER:
    meta=M[m]; diffs=[meta[s][0]-meta[s][1] for s in S]
    d=np.array(diffs) if meta["dir"]=="greater" else -np.array(diffs)
    p=wilcoxon(d,alternative="greater")[1] if len(d)>=2 else np.nan
    print(f"{meta['title']:26s} nwin={int((d>0).sum())}/7  P={p:.3f}")
