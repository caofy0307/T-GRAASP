# -*- coding: utf-8 -*-
"""Reproduce the rightmost column (per-cluster dM vs dV nRMSE scatter) of nrmse_figure.pdf."""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = "/myproject/soft_final/Rebuttle/tmp/tmp_out/percluster_mse"
DS = ["stereo", "slideseq", "visium", "gbm"]
TITLE = {"stereo": "Stereo-seq", "slideseq": "Slide-seqV2",
         "visium": "Visium HD", "gbm": "GBM"}
C_DOT = "#3B6FB6"

# Outlier patches (frozen nRMSE of v reaches 41); excluded to match the original figure
EXCLUDE = {"slideseq": ["r3c0", "r2c0"]}


def main():
    fig, axes = plt.subplots(1, len(DS), figsize=(14.4, 5.6), squeeze=False)
    for i, ds in enumerate(DS):
        d = pd.read_csv(f"{BASE}/{ds}_percluster_mse.csv")
        drop = EXCLUDE.get(ds, [])
        d = d[~d["slice"].isin(drop)]

        dm = d.delta_msc_nrmse.values
        dv = d.delta_vsc_nrmse.values

        ax = axes[0, i]
        ax.set_box_aspect(4 / 3)   # each panel height:width = 4:3 (portrait, 4×3)
        ax.scatter(dm, dv, s=20, color=C_DOT, alpha=0.45, edgecolors="none")
        sp = spearmanr(dm, dv)
        rho, pval = sp.correlation, sp.pvalue
        ax.set_xscale("symlog", linthresh=max(0.02, np.percentile(dm, 5)))
        ax.set_yscale("symlog", linthresh=max(0.05, np.percentile(dv, 5)))
        ax.set_xlabel(r"$\Delta m$ nRMSE", fontsize=12)
        ax.set_ylabel(r"$\Delta v$ nRMSE", fontsize=12)
        ax.set_title(f"{TITLE[ds]}\n(n={len(dm)})  Spearman ρ = {rho:+.2f}\nP = {pval:.1e}",
                     fontsize=13)
        ax.grid(color="#E6E6E6", lw=0.7)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=10)
        ax.axhline(0, color="#BFBFBF", lw=0.7)
        ax.axvline(0, color="#BFBFBF", lw=0.7)
        if drop:
            ax.text(0.02, 0.98, f"{', '.join(drop)} excluded", transform=ax.transAxes,
                    fontsize=9, color="#8A6D3B", va="top", ha="left", style="italic")

    fig.suptitle("R-aligned SC profiles: per-cluster nRMSE change (Δm vs Δv)",
                 fontsize=15, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    for ext in ("png", "pdf"):
        fig.savefig(f"{BASE}/nrmse_right_scatter.{ext}", dpi=300, bbox_inches="tight")
    print("saved:", f"{BASE}/nrmse_right_scatter.png/.pdf")

    # Print per-dataset statistics
    for ds in DS:
        d = pd.read_csv(f"{BASE}/{ds}_percluster_mse.csv")
        drop = EXCLUDE.get(ds, [])
        d = d[~d["slice"].isin(drop)]
        dm = d.delta_msc_nrmse.values
        dv = d.delta_vsc_nrmse.values
        rho = spearmanr(dm, dv).correlation
        print(f"{ds:9s} n={len(dm):4d}  Spearman ρ={rho:+.3f}  "
              f"Δm[{np.nanpercentile(dm,5):+.3f},{np.nanpercentile(dm,95):+.3f}]  "
              f"Δv[{np.nanpercentile(dv,5):+.3f},{np.nanpercentile(dv,95):+.3f}]")


if __name__ == "__main__":
    main()
