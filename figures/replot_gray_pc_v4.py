# -*- coding: utf-8 -*-
"""Replot grayscale PC combined maps (top2 + top3) for the v4 run directories."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

OUT   = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/tmp_out"
RAW   = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw"
MODELS = ["best_model_edge_noy_test_76","best_model_edge_y_MT_76",
          "best_model_knn_noy_test","best_model_knn_y_run"]
PAIRS  = ["LR","PPI"]
NS     = [100,250]

def load_ctx(model):
    ei = np.load(f"{OUT}/attribution_151676_{model}/pos_edge_index_run1_epoch1.npy").astype(int)
    tr = pd.read_csv(f"{RAW}/151676_truth.txt", sep=" ", header=0, index_col=0)
    tr.columns = [str(c).strip().strip('"').strip("'") for c in tr.columns]
    lab = pd.to_numeric(tr["layer"], errors="coerce").values
    valid = ~np.isnan(lab); lab = lab[valid].astype(float)
    pos = pd.read_csv(f"{RAW}/151676_position.txt", sep=" ", header=0, index_col=0)
    coords = pos.iloc[:, [4,5]].to_numpy(float)[valid]
    coords = coords[:, [1,0]]
    u, v = ei[0], ei[1]
    bm = lab[u] != lab[v]
    return coords, lab, u[bm], v[bm], u, v, bm

def plot_gray_pcs(coords, bu, bv, pc_vals, n_pc, outpath):
    """Uniform gray cells + grayscale edge importance, no legend. pc_vals: [n_pc, n_boundary]"""
    ncols = min(3, n_pc)
    nrows = int(np.ceil(n_pc / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(9*ncols, 8*nrows), dpi=200)
    if n_pc == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    segs = np.stack([coords[bu], coords[bv]], axis=1)
    vmin, vmax = float(pc_vals.min()), float(pc_vals.max())
    if vmax <= vmin:
        vmax = vmin + 1e-12
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.Greys
    vc = ~np.isnan(coords[:,0]) & ~np.isnan(coords[:,1])
    xmn,xmx = np.nanmin(coords[vc,0]), np.nanmax(coords[vc,0])
    ymn,ymx = np.nanmin(coords[vc,1]), np.nanmax(coords[vc,1])
    xp = max(xmx-xmn,1)*0.03; yp = max(ymx-ymn,1)*0.03
    for i in range(n_pc):
        ax = axes[i]
        lc = LineCollection(segs, colors=cmap(norm(pc_vals[i])), linewidths=1.2, alpha=0.85)
        ax.add_collection(lc)
        # uniform gray cell dots, no legend
        ax.scatter(coords[vc,0], coords[vc,1], s=3, c="gray", alpha=0.30, linewidths=0)
        ax.set_xlim(xmn-xp, xmx+xp); ax.set_ylim(ymn-yp, ymx+yp)
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
        ax.set_title(f"PC{i}", fontsize=13)
    for j in range(n_pc, len(axes)):
        axes[j].axis("off")
    fig.subplots_adjust(left=0.03, right=0.88, bottom=0.05, top=0.90, wspace=0.05, hspace=0.10)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cax = fig.add_axes([0.91, 0.18, 0.018, 0.64])
    fig.colorbar(sm, cax=cax).set_label("Edge importance")
    fig.suptitle(f"{os.path.basename(outpath)} (gray)", fontsize=14)
    fig.savefig(outpath, bbox_inches="tight", dpi=200)
    fig.savefig(os.path.splitext(outpath)[0]+".pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", outpath)

def main():
    for model in MODELS:
        coords, lab, bu, bv, u, v, bm = load_ctx(model)
        for pair in PAIRS:
            for N in NS:
                d = f"{OUT}/前额叶_v2/{model}/{pair}_ridge_v4_{N}"
                eaf = f"{d}/151676_edge_z_attr_boundary_GradAbs.npy"
                if not os.path.exists(eaf):
                    print(f"skip {d}"); continue
                ea = np.load(eaf)          # [E, k]
                pc_boundary = ea[bm, :].T  # [k, n_boundary]  (boundary edges only)
                kmax = pc_boundary.shape[0]
                # top3
                n3 = min(3, kmax)
                plot_gray_pcs(coords, bu, bv, pc_boundary[:n3], n3,
                              f"{d}/151676_boundary_edges_all_{n3}PCs_{'GradAbs'}_gray.png")
                # top2
                if kmax >= 2:
                    plot_gray_pcs(coords, bu, bv, pc_boundary[:2], 2,
                                  f"{d}/151676_boundary_edges_all_2PCs_{'GradAbs'}_gray.png")
    print("gray PC replot done for v4 16 dirs")

if __name__ == "__main__":
    main()
