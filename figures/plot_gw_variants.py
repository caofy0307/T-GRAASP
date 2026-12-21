#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real-vs-shuffle paired-line comparison of 6 D2 transforms."""
import numpy as np, pickle
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                            "font.size":9,"pdf.fonttype":42,"ps.fonttype":42})
import matplotlib.pyplot as plt

OUT="/myproject/SGE2/ARVGA/two_panel_output/"
with open(f"{OUT}/gw_variants.pkl","rb") as f:
    V=pickle.load(f)
S=[151507,151508,151509,151673,151674,151675,151676]

order=["C -S + minmax","D softplus(-S)","E -S + z-score",
       "I -S + 分位数匹配D1","G 1-sigmoid(S)","H kernel: e^-D1 vs sigmoid(S)"]
titles={"I -S + 分位数匹配D1":"I -S + quantile-match D1"}

fig,axes=plt.subplots(2,3,figsize=(11,7)); axes=axes.flatten()
for ax,name in zip(axes,order):
    sm,nwin,p=V[name]
    for s in S:
        rm,sm_=sm.loc[s,'real'],sm.loc[s,'shuffle']
        good = rm<sm_
        ax.plot([1,2],[rm,sm_],"-o",color="#009E73" if good else "#D55E00",
                alpha=0.85,lw=2,markersize=6,markeredgecolor="white",markeredgewidth=0.5,zorder=3)
    ax.text(0.5,0.97,f"paired P={p:.3f}\n({nwin}/7 consistent)",transform=ax.transAxes,
            ha="center",va="top",fontsize=10,bbox=dict(facecolor="white",edgecolor="none",alpha=0.8))
    ax.set_xlim(0.6,2.4); ax.set_xticks([1,2]); ax.set_xticklabels(["Real","Shuffle"])
    ax.set_title(titles.get(name, name),fontsize=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y",linestyle="--",alpha=0.4)
for ax in axes[5:]: ax.axis("off")
fig.suptitle("GW distance real vs shuffle across D2 transforms (lower = real better)",fontsize=12)
fig.tight_layout(rect=[0,0,1,0.95])
for ext in ("png","pdf"):
    fig.savefig(f"{OUT}/gw_variants_compare.{ext}",dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved:",f"{OUT}/gw_variants_compare.png/.pdf")
