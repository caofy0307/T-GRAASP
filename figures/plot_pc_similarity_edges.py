# -*- coding: utf-8 -*-
"""PC x PC similarity heatmap (edge-space metric): edge importance |z_u|+|z_v| per PC, Pearson r along shared edges."""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA

import allcellsG_pipeline as P        # reuse the dataset scenario table (--sample switches OUT/MAP/SAMPLE_ID)

# --sample {151676,151673,151673_4sample,151676_4sample,151673_4sample_v2,151676_4sample_v2}
# Default 151676 ⇒ paths are identical to before the change. Optional --models overrides the 4 attribution directory suffixes.
_PRE = argparse.ArgumentParser(add_help=False)
_PRE.add_argument("--sample", default="151676", choices=sorted(P.SCENARIOS))
_PRE.add_argument("--models", default="")
_PRE_ARGS, _ = _PRE.parse_known_args()
P.apply_scenario(_PRE_ARGS.sample)

OUT = P.OUT
RAW = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw"
SAMPLE_ID = P.SAMPLE_ID
ORDER = P.ORDER
MAP = dict(P.MAP)
if _PRE_ARGS.models:
    for _ab, _m in zip(ORDER, _PRE_ARGS.models.split(",")):
        MAP[_ab] = _m
PCA_VAR = 0.90
OLD_REF = f"{OUT}/corr_12x12_boundary_edges/corr_12x12_matrix.csv"   # old-figure matrix, used for the alignment check
OLD_SHORT = {"edge_noy": "P", "edge_y": "PL", "knn_noy": "D", "knn_y": "DL"}


def clean(c):
    return str(c).strip().strip('"').strip("'")


def load_ctx(model):
    idir = os.path.join(os.path.dirname(OUT), f"attribution_{SAMPLE_ID}_{model}")
    z = np.load(f"{idir}/node_embedding_z_run1_epoch1.npy").astype(np.float64)
    ei = np.load(f"{idir}/pos_edge_index_run1_epoch1.npy").astype(np.int64)
    tr = pd.read_csv(f"{RAW}/{SAMPLE_ID}_truth.txt", sep=" ", header=0, index_col=0)
    tr.columns = [clean(c) for c in tr.columns]
    raw = pd.to_numeric(tr["layer"], errors="coerce").to_numpy(dtype=float)
    valid = ~np.isnan(raw)
    if valid.sum() != z.shape[0]:
        valid = np.zeros(len(raw), dtype=bool); valid[:z.shape[0]] = True
    return z, ei[0], ei[1], raw[valid].astype(float)


def edge_key(a, b):
    a, b = int(a), int(b)
    return (a, b) if a <= b else (b, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", choices=["boundary", "allcells", "all"], required=True)
    ap.add_argument("--edges", choices=["boundary", "all"], default="boundary")
    ap.add_argument("--sample", default="151676", choices=sorted(P.SCENARIOS),
                    help="Dataset scenario (must match the module header; the header already switches global config accordingly)")
    ap.add_argument("--models", default="", help="Override the 4 attribution directory suffixes (PL,P,DL,D)")
    ap.add_argument("--n_pc", default="2,3",
                    help="How many PCs per model to tile; '2' emits only the 8PC version, '2,3' emits both (default)")
    ap.add_argument("--strategy", default="GradAbs", choices=["GradAbs", "GradXInput"],
                    help="Edge-importance definition: GradAbs=|z_u|+|z_v| (default, matches the old figure); GradXInput=2·|z_u⊙z_v|")
    args = ap.parse_args()
    n_pc_list = [int(x) for x in args.n_pc.split(",") if x.strip()]

    # ---- aligned naming (four fit × eval names, see tmp_scripts/_NAMING.md) ----
    #   all       : PCA fit on all cells × evaluate on all cells/all edges
    #   allfit    : PCA fit on all cells × evaluate only on boundary cells/boundary edges
    #   allcells  : PCA fit on boundary nodes × evaluate on all cells/all edges
    #   boundary  : PCA fit on boundary nodes × evaluate only on boundary cells/boundary edges
    _NAME = {("boundary", "boundary"): "boundary", ("allcells", "boundary"): "boundary",
             ("allcells", "all"): "allcells",
             ("all", "boundary"): "allfit", ("all", "all"): "all"}
    name = _NAME.get((args.fit, args.edges))
    if name is None:            # with boundary fit, z_pca of non-boundary nodes is 0; this combination degenerates
        raise SystemExit(f"degenerate combination --fit {args.fit} --edges {args.edges}, disabled")
    suffix = name + ("" if args.strategy == "GradAbs" else f"_{args.strategy}")
    dst = f"{OUT}/PC_similarity_edges_{suffix}"
    os.makedirs(dst, exist_ok=True)

    # ---- reference edge set: use the first model's edge order as the basis, align across models by undirected key ----
    z0, u0, v0, lab0 = load_ctx(MAP[ORDER[0]])
    if args.edges == "boundary":
        keep0 = np.where(lab0[u0] != lab0[v0])[0]
    else:
        keep0 = np.arange(len(u0))
    ref_keys = [edge_key(u0[i], v0[i]) for i in keep0]
    print(f"[{suffix}] reference edge set: {args.edges}  {len(ref_keys)} edges")

    # ---- each model: PCA → importance of each PC on the reference edges ----
    per_model = {}
    for ab in ORDER:
        model = MAP[ab]
        z, u, v, labels = load_ctx(model)
        if args.fit == "boundary":
            bm_ = labels[u] != labels[v]
            fit_nodes = np.unique(np.concatenate([u[bm_], v[bm_]]))
            p = PCA(n_components=PCA_VAR, random_state=0)
            sc = p.fit_transform(z[fit_nodes])
            zp = np.zeros((z.shape[0], sc.shape[1]))      # non-boundary nodes stay 0 (consistent with the old pipeline)
            zp[fit_nodes] = sc
        elif args.fit == "allcells":
            bnodes = np.unique(np.concatenate([u[labels[u] != labels[v]], v[labels[u] != labels[v]]]))
            p = PCA(n_components=PCA_VAR, random_state=0)
            p.fit(z[bnodes])
            zp = p.transform(z)                       # score all cells using the boundary-fitted PC basis
        else:
            p = PCA(n_components=PCA_VAR, random_state=0)
            zp = p.fit_transform(z)
        k = zp.shape[1]
        # edge importance [n_edges, k]:
        #   GradAbs   = |∇|        = |z_u| + |z_v|              (original definition, aligned with the old figure)
        #   GradXInput= grad×input = 2·|z_u ⊙ z_v|              (under inner-product logit ∇_u = z_v,
        #                            and the grad·input terms of the u and v ends add → z_v⊙z_u + z_u⊙z_v = 2 z_u⊙z_v)
        if args.strategy == "GradAbs":
            imp = np.abs(zp[u]) + np.abs(zp[v])
        else:
            imp = 2.0 * np.abs(zp[u] * zp[v])
        key2row = {edge_key(u[i], v[i]): i for i in range(len(u))}
        rows = np.array([key2row[kk] for kk in ref_keys], dtype=int)
        per_model[ab] = imp[rows, :]
        print(f"  {ab} ({model}): k={k}  importance {per_model[ab].shape}  PC mean={per_model[ab].mean(0).round(4)}")

    # ---- two tilings: 8PC(PC0,PC1) / 12PC(PC0,PC1,PC2) ----
    tag = "boundary edges" if args.edges == "boundary" else "all edges"
    for n_pc in n_pc_list:
        if any(per_model[ab].shape[1] < n_pc for ab in ORDER):
            print(f"  !! some model has fewer than {n_pc} PCs, skipping this tier"); continue
        cols, blocks = [], []
        for ab in ORDER:
            for i in range(n_pc):
                cols.append(f"{ab}-PC{i}")
                blocks.append(per_model[ab][:, i])
        X = np.column_stack(blocks)
        C = np.corrcoef(X, rowvar=False)
        S = pd.DataFrame(C, index=cols, columns=cols)
        S.to_csv(f"{dst}/{SAMPLE_ID}_{suffix}_{4*n_pc}PCs_edgecorr_matrix.csv")
        print(f"  [{4*n_pc}PCs] off-diagonal r median={np.median(C[~np.eye(len(cols),dtype=bool)]):.3f} "
              f"max={C[~np.eye(len(cols),dtype=bool)].max():.3f}")
        # clustered heatmap (rows and columns in the same order)
        Pd = 1.0 - S.values
        np.fill_diagonal(Pd, 0.0)
        Zl = linkage(squareform(Pd, checks=False), method="average")
        g = sns.clustermap(S, row_linkage=Zl, col_linkage=Zl, annot=True, fmt=".2f",
                           annot_kws={"size": 7}, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                           cbar_kws={"label": "Pearson r", "shrink": 0.6},
                           figsize=(9, 9), dendrogram_ratio=0.16, linewidths=0.4, linecolor="white")
        g.ax_heatmap.set_title(f"{SAMPLE_ID} {name} = PCA fit on "
                               f"{'ALL cells' if args.fit == 'all' else 'boundary nodes'} × "
                               f"evaluated on {'all' if args.edges == 'all' else 'BOUNDARY'} edges | "
                               f"PC×PC edge-importance Pearson r | {4*n_pc} PCs | {tag} "
                               f"(n={len(ref_keys)})", fontsize=10, pad=14)
        g.ax_heatmap.set_xlabel(""); g.ax_heatmap.set_ylabel("")
        plt.setp(g.ax_heatmap.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        plt.setp(g.ax_heatmap.get_yticklabels(), fontsize=8)
        out = f"{dst}/{SAMPLE_ID}_{suffix}_{4*n_pc}PCs_edgecorr_clustermap.png"
        g.savefig(out, bbox_inches="tight", dpi=200)
        g.savefig(os.path.splitext(out)[0] + ".pdf", bbox_inches="tight", format="pdf")
        plt.close("all")
        print(f"    saved: {os.path.basename(out)} (+.pdf)")

    # ---- alignment check against the old figure (only boundary fit × boundary edges × 12PC tier) ----
    if args.fit == "boundary" and args.edges == "boundary" and os.path.exists(OLD_REF):
        mine = pd.read_csv(f"{dst}/{SAMPLE_ID}_{suffix}_12PCs_edgecorr_matrix.csv", index_col=0)
        old = pd.read_csv(OLD_REF, index_col=0)
        ren = {c: f"{OLD_SHORT['_'.join(c.split('_')[:2])]}-PC{int(c.split('PC')[1])-1}" for c in old.index}
        old = old.rename(index=ren, columns=ren)
        common = [c for c in mine.index if c in old.index]
        d = np.abs(mine.loc[common, common].values - old.loc[common, common].values)
        print(f"\n[alignment check] vs the old corr_12x12_matrix.csv on {len(common)} common variables: "
              f"max absolute diff = {d.max():.3e}, mean = {d.mean():.3e}")
        print("            (<=1e-8 means my implementation matches the old figure; ~2.0 means some PC direction was flipped)")
    print(f"\noutput directory: {dst}")


if __name__ == "__main__":
    main()
