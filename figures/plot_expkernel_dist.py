#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distribution of exp(-D) vs exp(-Z.Z^T), minmax-normalized."""
import numpy as np, re, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import pairwise_distances
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42})
import matplotlib.pyplot as plt

CACHE="/myproject/SGE2/ARVGA/two_panel_output/gw_cache/"
RAW="/myproject/SGE2/raw/"
S=[151507,151508,151509,151673,151674,151675,151676]; N=300
TRI=np.triu_indices(N,1)

def load_array_coord(sid):
    tr=[]
    with open(f"{RAW}/{sid}_truth.txt") as f:
        for line in f:
            m=re.findall(r'\"([^\"]*)\"', line)
            if len(m)>=3 and m[0]!='barcode':
                try: tr.append({'barcode':m[1],'layer':int(m[2])})
                except: pass
    truth=pd.DataFrame(tr).set_index('barcode')
    pos=pd.read_csv(f"{RAW}/{sid}_position.txt", sep=r'\s+', header=0, index_col=0)
    common=truth.index.intersection(pos.index); truth=truth.loc[common]
    return pos.loc[common].iloc[:,[2,3]].values.astype(float)   # V3,V4 array grid coords

def minmax_off(M):
    v=M[TRI]; v=(v-v.min())/(v.max()-v.min()+1e-12); O=np.zeros_like(M); O[TRI]=v; return O

fig,axes=plt.subplots(2,4,figsize=(14,6)); axes=axes.flatten()
for k,sid in enumerate(S):
    ax=axes[k]
    coord=load_array_coord(sid); D=pairwise_distances(coord)
    idx=np.load(f"{CACHE}/idx_{sid}.npy").astype(int)
    Dsub=D[np.ix_(idx,idx)][:N,:N]
    zr=np.load(f"{CACHE}/z_real_{sid}_11.npy")[:N]
    zs=np.load(f"{CACHE}/z_shuf_{sid}_11.npy")[:N]
    d1=minmax_off(np.exp(-Dsub))[TRI]
    d2r=minmax_off(np.exp(-(zr@zr.T)))[TRI]
    d2s=minmax_off(np.exp(-(zs@zs.T)))[TRI]
    ax.hist(d1,bins=50,density=True,alpha=0.5,color="#9E9E9E",label="exp(-D) array")
    ax.hist(d2r,bins=50,density=True,alpha=0.5,color="#0072B2",label="exp(-Z·Zᵀ) real")
    ax.hist(d2s,bins=50,density=True,alpha=0.4,color="#D55E00",label="exp(-Z·Zᵀ) shuffle")
    rr=spearmanr(d1,d2r)[0]; rs=spearmanr(d1,d2s)[0]
    ax.set_title(f"{sid}\nSpearman: real={rr:+.2f}, shuf={rs:+.2f}",fontsize=8)
    ax.tick_params(labelsize=7)
axes[7].axis("off")
handles,labels=axes[0].get_legend_handles_labels()
axes[7].legend(handles,labels,loc="center",fontsize=9,frameon=False)
for ax in axes[:7]:
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.suptitle("exp(-D) vs exp(-Z·Zᵀ) distributions (array coords, minmax, n=300, run 11)",fontsize=12)
fig.tight_layout(rect=[0,0,1,0.95])
for ext in ("png","pdf"):
    fig.savefig(f"/myproject/SGE2/ARVGA/two_panel_output/gw_expkernel_dist.{ext}",dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved: /myproject/SGE2/ARVGA/two_panel_output/gw_expkernel_dist.png/.pdf")
