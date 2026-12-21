# -*- coding: utf-8 -*-
"""PC mode 3: PCA fitted on boundary nodes, then applied to all cells (edge importance on all edges)."""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA

import allcellsG_pipeline as P          # reuse the dataset scenario table (--sample switches OUT/MAP/SAMPLE_ID)

# --sample {151676,151673,151673_single_v2,151673_single_v2_allfit, ...}
# Default 151676 ⇒ paths are identical to before the change. Must be switched before `OUT = ...`.
_PRE = argparse.ArgumentParser(add_help=False)
_PRE.add_argument("--sample", default="151676", choices=sorted(P.SCENARIOS))
P.apply_scenario(_PRE.parse_known_args()[0].sample)

OUT = P.OUT
RAW = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw"
SAMPLE_ID = P.SAMPLE_ID
MAP = dict(P.MAP)
ORDER = P.ORDER
TOP_PCS, PCA_VAR, EDGE_STRATEGY = 3, 0.90, "GradAbs"
POINT_ALPHA = 0.70
LAYER_COLORS = {0: "#A8E890", 1: "#EA047E", 2: "#FF9A00", 3: "#FCE38A",
                4: "red", 5: "#00ADB5", 6: "#775F56"}


def clean(c):
    return str(c).strip().strip('"').strip("'")


def load_ctx(model):
    idir = os.path.join(os.path.dirname(OUT), f"attribution_{SAMPLE_ID}_{model}")
    z = np.load(f"{idir}/node_embedding_z_run1_epoch1.npy").astype(np.float64)
    ei = np.load(f"{idir}/pos_edge_index_run1_epoch1.npy").astype(np.int64)
    n_nodes = z.shape[0]
    tr = pd.read_csv(f"{RAW}/{SAMPLE_ID}_truth.txt", sep=" ", header=0, index_col=0)
    tr.columns = [clean(c) for c in tr.columns]
    raw = pd.to_numeric(tr["layer"], errors="coerce").to_numpy(dtype=float)
    valid = ~np.isnan(raw)
    if valid.sum() != n_nodes:
        valid = np.zeros(len(raw), dtype=bool); valid[:n_nodes] = True
    labels = raw[valid].astype(float)
    pos = pd.read_csv(f"{RAW}/{SAMPLE_ID}_position.txt", sep=" ", header=0, index_col=0)
    coords = pos.iloc[:, [4, 5]].to_numpy(dtype=float)[valid][:, [1, 0]]
    return z, ei[0], ei[1], labels, coords


def edge_importance(z_pca, eu, ev, strategy="GradAbs"):
    zu, zv = z_pca[eu], z_pca[ev]
    if strategy == "GradAbs":
        return np.abs(zv) + np.abs(zu)
    if strategy == "AbsGradInput":
        return 2.0 * np.abs(zu * zv)
    raise ValueError(strategy)


def scatter_cells_by_layer(ax, xy, lay, node_size=6, alpha=0.5):
    handles = []
    for lv in np.unique(lay):
        m = lay == lv
        lab = "WM" if int(lv) == 0 else f"Layer{int(lv)}"
        col = LAYER_COLORS.get(int(lv), plt.cm.tab10(int(lv) % 10))
        h = ax.scatter(xy[m, 0], xy[m, 1], s=node_size, c=[col], alpha=alpha,
                       linewidths=0, label=lab)
        handles.append(h)
    return handles


def plot_pcs(coords, eu, ev, pc_w, n_plot, outpath, title, labels,
             cell_style="all", boundary_mask=None, gray=False):
    """pc_w: [k, n_edges], PC importance over all edges (only the first n_plot PCs are plotted).
    cell_style: all=color all cells by layer; boundary=gray background points + colored boundary cells."""
    ncols = min(3, n_plot)
    nrows = int(np.ceil(n_plot / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(9 * ncols, 8 * nrows), dpi=200)
    axes = np.array(axes).flatten()

    segs = np.stack([coords[eu], coords[ev]], axis=1)
    vals_all = pc_w[:n_plot]
    vmin, vmax = float(vals_all.min()), float(vals_all.max())
    if vmax <= vmin:
        vmax = vmin + 1e-12
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.Greys

    vc = ~np.isnan(coords[:, 0]) & ~np.isnan(coords[:, 1])
    xmn, xmx = np.nanmin(coords[vc, 0]), np.nanmax(coords[vc, 0])
    ymn, ymx = np.nanmin(coords[vc, 1]), np.nanmax(coords[vc, 1])
    xpad, ypad = max(xmx - xmn, 1.0) * 0.03, max(ymx - ymn, 1.0) * 0.03

    for i in range(n_plot):
        ax = axes[i]
        lc = LineCollection(segs, colors=cmap(norm(vals_all[i])), linewidths=1.2, alpha=0.85)
        ax.add_collection(lc)
        if gray:
            ax.scatter(coords[vc, 0], coords[vc, 1], s=3, c="lightgray", alpha=0.35)
        elif cell_style == "all":
            handles = scatter_cells_by_layer(ax, coords[vc], labels[vc], node_size=8,
                                             alpha=POINT_ALPHA)
            ax.legend(handles=handles, fontsize=8, loc="best", framealpha=0.6)
        else:                                    # boundary: replicate the old-figure syntax
            bg = vc & (~boundary_mask)
            ax.scatter(coords[bg, 0], coords[bg, 1], s=3, c="lightgray", alpha=0.15)
            handles = scatter_cells_by_layer(ax, coords[vc & boundary_mask],
                                             labels[vc & boundary_mask], node_size=14,
                                             alpha=POINT_ALPHA)
            ax.legend(handles=handles, fontsize=8, loc="best", framealpha=0.6)
        ax.set_xlim(xmn - xpad, xmx + xpad)
        ax.set_ylim(ymn - ypad, ymx + ypad)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
        ax.set_title(f"PC{i}", fontsize=12)
    for j in range(n_plot, len(axes)):
        axes[j].axis("off")

    fig.subplots_adjust(left=0.03, right=0.88, bottom=0.05, top=0.90, wspace=0.05, hspace=0.10)
    cbar_ax = fig.add_axes([0.91, 0.18, 0.018, 0.64])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax).set_label("Edge importance", fontsize=10)
    fig.suptitle(title, fontsize=14)
    fig.savefig(outpath, bbox_inches="tight", dpi=200)
    fig.savefig(os.path.splitext(outpath)[0] + ".pdf", bbox_inches="tight", format="pdf")
    plt.close(fig)
    print(f"    saved: {os.path.basename(outpath)} (+.pdf)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="single model directory name")
    ap.add_argument("--models", default="", help="model abbreviations, comma-separated, e.g. PL,P,DL,D (takes precedence over --model)")
    ap.add_argument("--pair", required=True, choices=["LR", "PPI"])
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--cell_style", choices=["all", "boundary"], default="all",
                    help="all=color all cells by layer (default, i.e. applied to all cells); boundary=old-figure syntax")
    ap.add_argument("--fit", choices=["boundary", "all"], default="boundary",
                    help="boundary=PCA fit only on boundary nodes (third mode); "
                         "all=PCA fit and inference on all cells (mode 2 / all_nodes)")
    ap.add_argument("--sample", default="151676", choices=sorted(P.SCENARIOS),
                    help="Dataset scenario (must match the module header)")
    ap.add_argument("--edges", choices=["all", "boundary"], default="all",
                    help="On which batch of edges to compute PC importance and plot: all=all graph edges (default, original behavior); "
                         "boundary=only cross-layer boundary edges (endpoints are then necessarily boundary cells)")
    ap.add_argument("--n_pc", default="3,2",
                    help="Which top-PC combinations to plot; '2' emits only the top2 version, '3,2' emits both (default)")
    args = ap.parse_args()
    n_pc_list = [int(x) for x in args.n_pc.split(",") if x.strip()]

    if args.models:
        todo = [MAP[a] for a in args.models.split(",") if a in MAP]
    elif args.model:
        todo = [args.model]
    else:
        raise SystemExit("need --model or --models")

    for model in todo:
        print(f"\n=== {model} ({args.pair} N{args.N})  fit={args.fit} ===")
        z, u, v, labels, coords = load_ctx(model)
        n_nodes, n_edges = z.shape[0], u.size
        bmask_edge = labels[u] != labels[v]
        bnodes = np.unique(np.concatenate([u[bmask_edge], v[bmask_edge]]))
        print(f"  nodes {n_nodes}  edges {n_edges}  boundary edges {int(bmask_edge.sum())}  boundary nodes {len(bnodes)}")

        # (1) fit PCA: boundary=only boundary nodes; all=all cells
        fit_nodes = bnodes if args.fit == "boundary" else np.arange(n_nodes)
        pca = PCA(n_components=PCA_VAR, random_state=0)
        zb = pca.fit_transform(z[fit_nodes])
        k = zb.shape[1]
        print(f"  {args.fit} PCA: fit nodes {len(fit_nodes)}  k={k}  "
              f"cumulative explained variance={pca.explained_variance_ratio_.sum():.4f}")
        # (2) apply the PC basis to [all cells]
        z_pca_all = pca.transform(z)
        # (3) compute PC importance on the specified edges (with --edges boundary, only cross-layer boundary edges → endpoints are necessarily boundary cells)
        if args.edges == "boundary":
            uu, vv = u[bmask_edge], v[bmask_edge]
        else:
            uu, vv = u, v
        n_edges_used = uu.size
        pc_w = edge_importance(z_pca_all, uu, vv, EDGE_STRATEGY).T        # [k, n_edges_used]
        bmask_node = np.zeros(n_nodes, dtype=bool); bmask_node[bnodes] = True

        # ---- aligned naming (four fit × eval names, see tmp_scripts/_NAMING.md) ----
        _NAME = {("boundary", "boundary"): "boundary", ("boundary", "all"): "allcells",
                 ("all", "boundary"): "allfit",       ("all", "all"): "all"}
        suffix = _NAME[(args.fit, args.edges)]
        d = f"{OUT}/{model}/{args.pair}_ridge_v4_{args.N}_{suffix}"
        os.makedirs(d, exist_ok=True)
        np.save(f"{d}/{SAMPLE_ID}_edge_z_attr_{suffix}_{EDGE_STRATEGY}.npy", pc_w.T)

        # filename tag = definition name; add _bdcell when the render style is "boundary cells"
        tag = suffix + ("" if args.cell_style == "all" else "_bdcell")
        edge_txt = "boundary edges only" if args.edges == "boundary" else "all graph edges"
        fit_txt = (f"boundary-fit PCA ({len(fit_nodes)} boundary nodes) applied to ALL cells"
                   if args.fit == "boundary" else
                   f"ALL-cells fit PCA ({len(fit_nodes)} nodes, mode: all_nodes)")
        for n_plot in n_pc_list:
            if n_plot > k:
                continue
            base = f"{d}/{SAMPLE_ID}_{model}_{tag}_{n_plot}PCs_{EDGE_STRATEGY}"
            ttl = (f"{SAMPLE_ID} {model} | {fit_txt} "
                   f"({args.cell_style} cells, {n_edges_used} edges: {edge_txt}): "
                   f"Top {n_plot} PCs edge importance")
            plot_pcs(coords, uu, vv, pc_w, n_plot, base + ".png", ttl, labels,
                     cell_style=args.cell_style, boundary_mask=bmask_node, gray=False)
            plot_pcs(coords, uu, vv, pc_w, n_plot, base + "_gray.png",
                     ttl, labels, cell_style=args.cell_style, boundary_mask=bmask_node, gray=True)
        print(f"  output directory: {d}")


if __name__ == "__main__":
    main()
