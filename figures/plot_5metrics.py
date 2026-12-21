#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1x5 paired-line plot: corr / kl_adj / wasserstein / gw(-S) / MI."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                            "font.size":10.5,"axes.linewidth":1.0,"pdf.fonttype":42,"ps.fonttype":42})
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

OUT="/myproject/SGE2/ARVGA/two_panel_output/"
old=pd.read_csv(f"{OUT}/panelB_metrics_with_gw_z.csv")           # corr/kl_adj/wasserstein
fixed=pd.read_csv(f"{OUT}/panelB_metrics_with_gw_z_fixed.csv")   # gw(-S)
mi=pd.read_csv(f"{OUT}/mi_per_run.csv")                          # mi

old3=old[old.metric!="gw"][["sample","run","metric","real","shuffle"]]
gw=fixed[["sample","run","metric","real","shuffle"]]
miw=mi.pivot_table(index=["sample","run"],columns="label",values="mi").reset_index()
miw["metric"]="mi"; miw=miw.rename(columns={"real":"real","shuffle":"shuffle"})
data=pd.concat([old3,gw,miw[["sample","run","metric","real","shuffle"]]],ignore_index=True)

S=[151507,151508,151509,151673,151674,151675,151676]
METRICS=["corr","kl_adj","wasserstein","gw","mi"]
TITLES={"corr":"Correlation","kl_adj":"KL (adj)","wasserstein":"Wasserstein (edge length)",
        "gw":"Gromov-Wasserstein (-z·zᵀ)","mi":"Mutual information"}
DIR={"corr":"greater","kl_adj":"less","wasserstein":"less","gw":"less","mi":"greater"}

fig,axes=plt.subplots(1,5,figsize=(12.5,4.6))
for ax,m in zip(axes,METRICS):
    sub=data[data.metric==m]
    sm=sub.groupby("sample")[["real","shuffle"]].mean()
    diffs=[]
    for s in S:
        rm,sh=sm.loc[s,"real"],sm.loc[s,"shuffle"]
        good=(rm>sh) if DIR[m]=="greater" else (rm<sh)
        diffs.append(rm-sh)
        ax.plot([1,2],[rm,sh],"-o",color="#009E73" if good else "#D55E00",
                alpha=0.85,lw=2,markersize=7,markeredgecolor="white",markeredgewidth=0.6,zorder=3)
    d=np.array(diffs) if DIR[m]=="greater" else -np.array(diffs)
    p=wilcoxon(d,alternative="greater")[1] if len(d)>=2 else np.nan
    nwin=int((d>0).sum())
    ax.text(0.5,0.97,f"paired P={p:.3f}\n({nwin}/{len(d)} consistent)",
            transform=ax.transAxes,ha="center",va="top",fontsize=9,
            bbox=dict(facecolor="white",edgecolor="none",alpha=0.8))
    ax.set_xlim(0.6,2.4); ax.set_xticks([1,2]); ax.set_xticklabels(["Real","Shuffle"],fontsize=11)
    ax.set_title(TITLES[m],fontsize=10.5)
    ax.tick_params(labelsize=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y",linestyle="--",alpha=0.4)
axes[0].set_ylabel("metric value",fontsize=10)
fig.suptitle("Paired per-sample comparison (lines = samples)",fontsize=13)
fig.tight_layout(rect=[0,0.02,1,0.93])
for ext in ("png","pdf"):
    fig.savefig(f"{OUT}/fig_5metrics_paired_lines.{ext}",dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved:",f"{OUT}/fig_5metrics_paired_lines.png/.pdf")
for m in METRICS:
    sub=data[data.metric==m]; sm=sub.groupby("sample")[["real","shuffle"]].mean()
    diff=sm.real-sm.shuffle; d=diff if DIR[m]=="greater" else -diff
    p=wilcoxon(d.values,alternative="greater")[1] if len(d)>=2 else np.nan
    print(f"{TITLES[m]:32s} nwin={int((d>0).sum())}/7  P={p:.3f}")
