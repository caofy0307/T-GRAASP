#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distribution of D1 (physical distance) vs D2 (latent -z.z^T), off-diagonal upper triangle."""
import numpy as np, glob, os
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

CACHE = "/myproject/SGE2/ARVGA/two_panel_output/gw_cache/"
OUT = "/myproject/SGE2/ARVGA/two_panel_output/"
SAMPLES = [151507, 151508, 151509, 151673, 151674, 151675, 151676]
N = 300

def offdiag(M):
    return M[np.triu_indices(M.shape[0], k=1)]

def D2_from_z(z):
    S = z @ z.T
    D2 = -S
    np.fill_diagonal(D2, 0.0)
    D2 = (D2 - D2.min()) / (D2.max() - D2.min() + 1e-12)
    return D2

fig, axes = plt.subplots(2, 4, figsize=(14, 6))
axes = axes.flatten()
for k, sid in enumerate(SAMPLES):
    ax = axes[k]
    D1 = np.load(f"{CACHE}/D1_sub_{sid}.npy")[:N, :N]
    D1 = D1 / D1.max()
    zr = np.load(f"{CACHE}/z_real_{sid}_11.npy")[:N]
    zs = np.load(f"{CACHE}/z_shuf_{sid}_11.npy")[:N]
    Dr, Ds = D2_from_z(zr), D2_from_z(zs)
    a = offdiag(D1); b = offdiag(Dr); c = offdiag(Ds)
    ax.hist(a, bins=50, density=True, alpha=0.5, color="#9E9E9E", label="D1 (coord)")
    ax.hist(b, bins=50, density=True, alpha=0.5, color="#0072B2", label="D2 real (−z·zᵀ)")
    ax.hist(c, bins=50, density=True, alpha=0.4, color="#D55E00", label="D2 shuffle")
    rho_r = spearmanr(a, b)[0]; rho_s = spearmanr(a, c)[0]
    ax.set_title(f"{sid}\nSpearman D1–D2: real={rho_r:+.2f}, shuf={rho_s:+.2f}", fontsize=8)
    ax.tick_params(labelsize=7)
axes[7].axis("off")
handles, labels = axes[0].get_legend_handles_labels()
axes[7].legend(handles, labels, loc="center", fontsize=9, frameon=False)
for ax in axes[:7]:
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.suptitle("Distance-matrix value distributions (off-diagonal, n=300 spots, run 11)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/gw_D1D2_dist.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"saved: {OUT}/gw_D1D2_dist.png/.pdf")
