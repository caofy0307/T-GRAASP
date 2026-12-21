#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired-line plot of three GW variants."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                            "font.size":11,"axes.linewidth":1.0,"pdf.fonttype":42,"ps.fonttype":42})
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

S=[151507,151508,151509,151673,151674,151675,151676]
VARIANTS = [
 ("GW: -S + minmax", {
   151507:(0.3207,0.3281),151508:(0.3044,0.3501),151509:(0.3784,0.3844),
   151673:(0.3463,0.3697),151674:(0.3825,0.3864),151675:(0.3491,0.4655),151676:(0.3316,0.4198)}),
 ("GW: kernel e^-D1 vs sigma(S)", {
   151507:(0.3560,0.3616),151508:(0.3843,0.3397),151509:(0.3371,0.3395),
   151673:(0.3384,0.3526),151674:(0.3408,0.3490),151675:(0.3485,0.3516),151676:(0.3417,0.3753)}),
 ("GW: -S + rank->normal", {
   151507:(0.8147,0.8174),151508:(0.8848,0.7539),151509:(0.7469,0.7473),
   151673:(0.7663,0.7863),151674:(0.7471,0.7672),151675:(0.8071,0.8097),151676:(0.7502,0.7769)}),
]

fig,axes=plt.subplots(1,3,figsize=(10,4.6))
for ax,(name,d) in zip(axes,VARIANTS):
    diffs=[]
    for s in S:
        rm,sm=d[s]; good=rm<sm
        diffs.append(rm-sm)
        ax.plot([1,2],[rm,sm],"-o",color="#009E73" if good else "#D55E00",
                alpha=0.85,lw=2,markersize=7,markeredgecolor="white",markeredgewidth=0.6,zorder=3)
    darr=-np.array(diffs)
    p=wilcoxon(darr,alternative="greater")[1] if len(darr)>=2 else np.nan
    nwin=int((darr>0).sum())
    ax.text(0.5,0.97,f"paired P={p:.3f}\n({nwin}/{len(darr)} consistent)",
            transform=ax.transAxes,ha="center",va="top",fontsize=10,
            bbox=dict(facecolor="white",edgecolor="none",alpha=0.8))
    ax.set_xlim(0.6,2.4); ax.set_xticks([1,2]); ax.set_xticklabels(["Real","Shuffle"],fontsize=12)
    ax.set_title(name,fontsize=10.5)
    ax.tick_params(labelsize=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y",linestyle="--",alpha=0.4)
axes[0].set_ylabel("Gromov-Wasserstein distance",fontsize=10)
fig.suptitle("Paired per-sample comparison (lines = samples)",fontsize=13)
fig.tight_layout(rect=[0,0.02,1,0.93])
for ext in ("png","pdf"):
    fig.savefig("/myproject/SGE2/ARVGA/two_panel_output/gw_variants_pairedlines."+ext,dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved: /myproject/SGE2/ARVGA/two_panel_output/gw_variants_pairedlines.png/.pdf")
