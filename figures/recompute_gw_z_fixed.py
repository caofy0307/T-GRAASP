#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Corrected GW D2 direction: D2 = -(z @ z^T)."""
import numpy as np, pandas as pd, os, glob, sys
from scipy.stats import wilcoxon
import ot

OUT = "/myproject/SGE2/ARVGA/two_panel_output/"
CACHE = f"{OUT}/gw_cache/"
SAMPLES = ["151507", "151508", "151509", "151673", "151674", "151675", "151676"]
N_PTS = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def gw_z_fixed(D1_sub, z_sub):
    S = z_sub @ z_sub.T
    D2 = -S
    np.fill_diagonal(D2, 0.0)
    dmin, dmax = D2.min(), D2.max()
    D2 = (D2 - dmin) / (dmax - dmin + 1e-12)
    D1 = D1_sub / (D1_sub.max() + 1e-12)
    n = D1.shape[0]
    p = np.ones(n) / n
    gw2 = ot.gromov.gromov_wasserstein2(D1, D2, p, p, loss_fun='square_loss', max_iter=100)
    return float(np.sqrt(max(gw2, 0.0)))


rows = []
for sid in SAMPLES:
    D1 = np.load(f"{CACHE}/D1_sub_{sid}.npy")[:N_PTS, :N_PTS]
    for lab, tag in [("real", "z_real"), ("shuffle", "z_shuf")]:
        for f in sorted(glob.glob(f"{CACHE}/{tag}_{sid}_*.npy")):
            run = int(f.split("_")[-1].split(".")[0])
            z = np.load(f)[:N_PTS]
            g = gw_z_fixed(D1, z)
            rows.append(dict(sample=sid, run=run, label=lab, gw=g))
            print(f"  {sid} {lab} run{run}: gw={g:.4f}", flush=True)

gdf = pd.DataFrame(rows)
wide = gdf.pivot_table(index=["sample", "run"], columns="label", values="gw").reset_index()
wide["metric"] = "gw"
wide.to_csv(f"{OUT}/panelB_metrics_with_gw_z_fixed.csv", index=False)

sm = wide.groupby("sample")[["real", "shuffle"]].mean()
diff = sm.real - sm.shuffle
d = -diff  # lower gw is better
p = wilcoxon(d.values, alternative="greater")[1] if len(d) >= 2 else np.nan
print("\n=== GW(z, fixed D2 = -z@zT, N_PTS=%d) ===" % N_PTS)
for s in SAMPLES:
    if s in sm.index:
        print(f"  {s}: real={sm.loc[s,'real']:.4f}  shuffle={sm.loc[s,'shuffle']:.4f}")
print(f"  n(real better) = {int((d>0).sum())}/{len(d)}   one-sided paired Wilcoxon P={p:.3f}")
