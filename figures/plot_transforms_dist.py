#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distribution comparison of three D2 transforms (run 11)."""
import numpy as np
from scipy.stats import spearmanr, norm
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42})
import matplotlib.pyplot as plt

CACHE="/myproject/SGE2/ARVGA/two_panel_output/gw_cache/"
sid=151676; N=300
TRI=np.triu_indices(N,1)
D1=np.load(f"{CACHE}/D1_sub_{sid}.npy")[:N,:N]
zr=np.load(f"{CACHE}/z_real_{sid}_11.npy")[:N]
zs=np.load(f"{CACHE}/z_shuf_{sid}_11.npy")[:N]

def off(M): return M[TRI]
def minmax_off(M):
    v=off(M); v=(v-v.min())/(v.max()-v.min()+1e-12)
    O=np.zeros_like(M); O[TRI]=v; return O
def rank_normal(M):
    v=off(M); order=np.argsort(np.argsort(v)); q=(order+0.5)/len(v)
    O=np.zeros_like(M); O[TRI]=norm.ppf(q); return O

def D2_minmax(z):  return minmax_off(-(z@z.T))
def D2_exp(z):     return minmax_off(np.exp(-(z@z.T)))
def D2_rn(z):      return rank_normal(-(z@z.T))

panels = [
    ("A: -S + minmax",   D1/D1.max(), D2_minmax(zr), D2_minmax(zs)),
    ("B: e^(-S) + minmax", D1/D1.max(), D2_exp(zr), D2_exp(zs)),
    ("C: rank->normal",  rank_normal(D1), D2_rn(zr), D2_rn(zs)),
]

fig,axes=plt.subplots(1,3,figsize=(13,3.8))
for ax,(name,d1,d2r,d2s) in zip(axes,panels):
    a,b,c=off(d1),off(d2r),off(d2s)
    ax.hist(a,bins=60,density=True,alpha=0.5,color="#9E9E9E",label="D1 (coord)")
    ax.hist(b,bins=60,density=True,alpha=0.5,color="#0072B2",label="D2 real")
    ax.hist(c,bins=60,density=True,alpha=0.4,color="#D55E00",label="D2 shuffle")
    rr=spearmanr(a,b)[0]; rs=spearmanr(a,c)[0]
    ax.set_title(f"{name}\nSpearman D1-D2: real={rr:+.2f}, shuf={rs:+.2f}",fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
axes[0].set_ylabel("density",fontsize=9)
axes[0].legend(fontsize=8,frameon=False)
fig.suptitle("Distance-matrix value distributions across transforms (151676, run 11, n=300)",fontsize=11)
fig.tight_layout(rect=[0,0,1,0.93])
for ext in ("png","pdf"):
    fig.savefig(f"/myproject/SGE2/ARVGA/two_panel_output/gw_transforms_dist.{ext}",dpi=200,bbox_inches="tight")
plt.close(fig)
print("saved: /myproject/SGE2/ARVGA/two_panel_output/gw_transforms_dist.png/.pdf")
