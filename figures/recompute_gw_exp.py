#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D2 = exp(-z.z^T) with D1 distribution alignment, then GW."""
import numpy as np, glob, sys
from scipy.stats import wilcoxon
import ot

CACHE = "/myproject/SGE2/ARVGA/two_panel_output/gw_cache/"
SAMPLES = [151507, 151508, 151509, 151673, 151674, 151675, 151676]
N = 300
TRI = np.triu_indices(N, 1)

def gw(D1, D2):
    p = np.ones(N)/N
    gw2 = ot.gromov.gromov_wasserstein2(D1, D2, p, p, loss_fun='square_loss', max_iter=100)
    return float(np.sqrt(max(gw2, 0.0)))

def variant_C(D1, z):
    S = z @ z.T
    D2 = -S
    np.fill_diagonal(D2, 0.0)
    D2 = (D2 - D2.min()) / (D2.max() - D2.min() + 1e-12)
    return gw(D1/D1.max(), D2)

def variant_A(D1, z):
    S = z @ z.T
    D2 = np.exp(-S)
    np.fill_diagonal(D2, 0.0)
    D2 = (D2 - D2.min()) / (D2.max() - D2.min() + 1e-12)
    return gw(D1/D1.max(), D2)

def variant_B(D1, z):
    # Quantile matching: D2's upper-triangle values take the set of D1's upper-triangle values (rank-aligned), so the distribution matches D1 exactly
    S = z @ z.T
    D2 = np.exp(-S)
    np.fill_diagonal(D2, 0.0)
    d1 = D1[TRI]
    d2 = D2[TRI]
    order = np.argsort(np.argsort(d2))
    matched = np.sort(d1)[order]
    D2m = np.zeros_like(D2)
    D2m[TRI] = matched
    D2m = D2m + D2m.T
    return gw(D1, D2m)   # D1 uses original values; D2 shares the same value set

for name, fn in [("C: -S + minmax", variant_C), ("A: e^-S + minmax", variant_A), ("B: e^-S + quantile", variant_B)]:
    rows = []
    for sid in SAMPLES:
        D1 = np.load(f"{CACHE}/D1_sub_{sid}.npy")[:N, :N]
        for lab, tag in [("real", "z_real"), ("shuffle", "z_shuf")]:
            for f in sorted(glob.glob(f"{CACHE}/{tag}_{sid}_*.npy")):
                run = int(f.split("_")[-1].split(".")[0])
                z = np.load(f)[:N]
                rows.append(dict(sample=sid, run=run, label=lab, gw=fn(D1, z)))
    import pandas as pd
    gdf = pd.DataFrame(rows)
    sm = gdf.groupby(["sample", "label"])["gw"].mean().unstack()
    diff = sm.real - sm.shuffle
    d = -diff
    p = wilcoxon(d.values, alternative="greater")[1] if len(d) >= 2 else np.nan
    print(f"\n=== {name} ===")
    for sid in SAMPLES:
        print(f"  {sid}: real={sm.loc[sid,'real']:.4f}  shuffle={sm.loc[sid,'shuffle']:.4f}")
    print(f"  n(real better)={int((d>0).sum())}/{len(d)}   one-sided paired Wilcoxon P={p:.3f}")
