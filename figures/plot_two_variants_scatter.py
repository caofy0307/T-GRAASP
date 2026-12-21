#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real-vs-shuffle scatter of kernel vs rank->normal transforms."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                            "font.size":10,"pdf.fonttype":42,"ps.fonttype":42})
import matplotlib.pyplot as plt

S=[151507,151508,151509,151673,151674,151675,151676]
data = {
 "kernel: e^-D1 vs σ(S)": {
   151507:(0.3560,0.3616),151508:(0.3843,0.3397),151509:(0.3371,0.3395),
   151673:(0.3384,0.3526),151674:(0.3408,0.3490),151675:(0.3485,0.3516),151676:(0.3417,0.3753)},
 "-S + rank->normal": {
   151507:(0.8147,0.8174),151508:(0.8848,0.7539),151509:(0.7469,0.7473),
   151673:(0.7663,0.7863),151674:(0.7471,0.7672),151675:(0.8071,0.8097),151676:(0.7502,0.7769)},
}

fig,axes=plt.subplots(1,2,figsize=(9,4.2))
for ax,(name,d) in zip(axes,data.items()):
    real=np.array([d[s][0] for s in S]); shuf=np.array([d[s][1] for s in S])
    better=real<shuf
    ax.scatter(real[better],shuf[better],s=60,c="#009E73",edgecolors="white",linewidths=0.6,zorder=3)
    ax.scatter(real[~better],shuf[~better],s=60,c="#D55E00",edgecolors="white",linewidths=0.6,zorder=3)
    for s,r,sh in zip(S,real,shuf):
        ax.annotate(str(s), (r,sh), textcoords="offset points", xytext=(5,3), fontsize=7)
    lo=min(real.min(),shuf.min()); hi=max(real.max(),shuf.max())
    pad=(hi-lo)*0.08
    ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],"--",color="gray",lw=1,zorder=1)
    ax.set_xlabel("GW real",fontsize=10); ax.set_ylabel("GW shuffle",fontsize=10)
    ax.set_title(f"{name}\n(below diagonal = real better; {int(better.sum())}/7)",fontsize=10)
    ax.set_aspect("equal")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(linestyle="--",alpha=0.3)
fig.tight_layout()
for ext in ("png","pdf"):
    fig.savefig(f"/myproject/SGE2/ARVGA/two_panel_output/gw_two_variants_scatter.{ext}",dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved: /myproject/SGE2/ARVGA/two_panel_output/gw_two_variants_scatter.png/.pdf")
