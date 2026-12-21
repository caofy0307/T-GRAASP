#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Three-row distribution plot: Panel5 / Panel6 / MI."""
import numpy as np, re, pandas as pd
from sklearn.metrics import pairwise_distances
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42})
import matplotlib.pyplot as plt

CACHE="/myproject/SGE2/ARVGA/two_panel_output/gw_cache/"
RAW="/myproject/SGE2/raw/"
S=[151507,151508,151509,151673,151674,151675,151676]; N=300
TRI=np.triu_indices(N,1)
def load_coord(sid):
    tr=[]
    with open(f"{RAW}/{sid}_truth.txt") as f:
        for l in f:
            m=re.findall(r'\"([^\"]*)\"',l)
            if len(m)>=3 and m[0]!='barcode':
                try: tr.append({'barcode':m[1],'layer':int(m[2])})
                except: pass
    t=pd.DataFrame(tr).set_index('barcode'); p=pd.read_csv(f"{RAW}/{sid}_position.txt",sep=r'\s+',header=0,index_col=0)
    c=t.index.intersection(p.index); return p.loc[c].iloc[:,[2,3]].values.astype(float)
def mm(M):
    v=M[TRI]; v=(v-v.min())/(v.max()-v.min()+1e-12); O=np.zeros_like(M); O[TRI]=v; return O

fig,axes=plt.subplots(3,7,figsize=(21,9))
for j,sid in enumerate(S):
    idx=np.load(f"{CACHE}/idx_{sid}.npy").astype(int)[:N]
    D=pairwise_distances(load_coord(sid))[np.ix_(idx,idx)]
    zr=np.load(f"{CACHE}/z_real_{sid}_11.npy")[:N]; zs=np.load(f"{CACHE}/z_shuf_{sid}_11.npy")[:N]
    # Panel5
    ax=axes[0,j]
    ax.hist(mm(D)[TRI],bins=50,density=True,alpha=0.5,color="#9E9E9E",label="D")
    ax.hist(mm(-(zr@zr.T))[TRI],bins=50,density=True,alpha=0.5,color="#0072B2",label="-Z·Zᵀ real")
    ax.hist(mm(-(zs@zs.T))[TRI],bins=50,density=True,alpha=0.4,color="#D55E00",label="-Z·Zᵀ shuf")
    ax.set_title(f"{sid}",fontsize=9); ax.tick_params(labelsize=7)
    # Panel6
    ax=axes[1,j]
    ax.hist(mm(np.exp(-D))[TRI],bins=50,density=True,alpha=0.5,color="#9E9E9E",label="exp(-D)")
    ax.hist(mm(np.exp(-(zr@zr.T)))[TRI],bins=50,density=True,alpha=0.5,color="#0072B2",label="exp(-Z·Zᵀ) real")
    ax.hist(mm(np.exp(-(zs@zs.T)))[TRI],bins=50,density=True,alpha=0.4,color="#D55E00",label="exp(-Z·Zᵀ) shuf")
    ax.set_title(f"{sid}",fontsize=9); ax.tick_params(labelsize=7)
    # MI
    ax=axes[2,j]
    ax.hist(D[TRI]/D[TRI].max(),bins=50,density=True,alpha=0.5,color="#9E9E9E",label="D")
    ax.hist((zr@zr.T)[TRI],bins=50,density=True,alpha=0.5,color="#0072B2",label="Z·Zᵀ real")
    ax.hist((zs@zs.T)[TRI],bins=50,density=True,alpha=0.4,color="#D55E00",label="Z·Zᵀ shuf")
    ax.set_title(f"{sid}",fontsize=9); ax.tick_params(labelsize=7)
for ax in axes.flat:
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
axes[0,0].set_ylabel("Panel5\nD vs -Z·Zᵀ",fontsize=9)
axes[1,0].set_ylabel("Panel6\nexp(-D) vs exp(-Z·Zᵀ)",fontsize=9)
axes[2,0].set_ylabel("MI\nD vs Z·Zᵀ",fontsize=9)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper center",ncol=3,fontsize=9,frameon=False)
fig.tight_layout(rect=[0,0,1,0.96])
for ext in ("png","pdf"):
    fig.savefig(f"/myproject/SGE2/ARVGA/two_panel_output/gw_p5p6mi_dist.{ext}",dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved: /myproject/SGE2/ARVGA/two_panel_output/gw_p5p6mi_dist.png/.pdf")
