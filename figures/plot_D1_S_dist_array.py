#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distribution of D1 (array distance) vs Z.Z^T (latent similarity), run 11."""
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

fig,axes=plt.subplots(2,4,figsize=(14,6)); axes=axes.flatten()
for k,sid in enumerate(S):
    ax=axes[k]
    idx=np.load(f"{CACHE}/idx_{sid}.npy").astype(int)[:N]
    D=pairwise_distances(load_coord(sid))[np.ix_(idx,idx)]
    zr=np.load(f"{CACHE}/z_real_{sid}_11.npy")[:N]; zs=np.load(f"{CACHE}/z_shuf_{sid}_11.npy")[:N]
    d1=D[TRI]; sr=(zr@zr.T)[TRI]; ss=(zs@zs.T)[TRI]
    ax.hist(d1/d1.max(),bins=50,density=True,alpha=0.5,color="#9E9E9E",label="D1 (array dist)")
    ax.hist(sr,bins=50,density=True,alpha=0.5,color="#0072B2",label="Z·Zᵀ real")
    ax.hist(ss,bins=50,density=True,alpha=0.4,color="#D55E00",label="Z·Zᵀ shuffle")
    ax.set_title(f"{sid}\nSpearman(D1, Z·Zᵀ): real={spearmanr(d1,sr)[0]:+.2f}, shuf={spearmanr(d1,ss)[0]:+.2f}",fontsize=8)
    ax.tick_params(labelsize=7)
axes[7].axis("off")
handles,labels=axes[0].get_legend_handles_labels()
axes[7].legend(handles,labels,loc="center",fontsize=9,frameon=False)
for ax in axes[:7]:
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.suptitle("D1 (array distance) vs Z·Zᵀ distributions (run 11, n=300)",fontsize=12)
fig.tight_layout(rect=[0,0,1,0.95])
for ext in ("png","pdf"):
    fig.savefig(f"/myproject/SGE2/ARVGA/two_panel_output/gw_D1_S_dist_array.{ext}",dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved: /myproject/SGE2/ARVGA/two_panel_output/gw_D1_S_dist_array.png/.pdf")
