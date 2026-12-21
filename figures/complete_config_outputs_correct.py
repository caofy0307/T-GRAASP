# -*- coding: utf-8 -*-
"""Generate the complete analysis outputs for a config (default boundary + ge2 + N=64)."""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.linalg import cho_factor, cho_solve
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

OUT = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/tmp_out/前额叶_v2"
RAW = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw"
RES = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp"
LR_FILE = f"{RES}/PPI_LR_corr/PPI_LR.txt"
PPI_FILE = "/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/PPI/PPI.connect1_400.txt"
ANNO = f"{RES}/context_ppi/gene_symbol_id_mapping_CORRECT.csv"
MARKERS = f"{OUT}/151676_markers_all_layers_sig.csv"
MAP = {"PL": "best_model_edge_y_MT_76", "P": "best_model_edge_noy_test_76",
       "DL": "best_model_knn_y_run", "D": "best_model_knn_noy_test"}
ORDER = ["PL", "P", "DL", "D"]
ALPHA, NPERM, SEED, CHUNK = 10.0, 1000, 42, 200
POINT_S, MARKER, POINT_ALPHA = 37.908, "h", 0.70
LAYER_COLORS = {0: "#A8E890", 1: "#EA047E", 2: "#FF9A00", 3: "#FCE38A",
                4: "red", 5: "#00ADB5", 6: "#775F56"}


def clean(c): return str(c).strip().strip('"').strip("'")


def load_ctx(model):
    idir = os.path.join(os.path.dirname(OUT), f"attribution_151676_{model}")
    x = np.load(f"{idir}/node_input_x_run1_epoch1.npy").astype(np.float64)
    z = np.load(f"{idir}/node_embedding_z_run1_epoch1.npy").astype(np.float64)
    ei = np.load(f"{idir}/pos_edge_index_run1_epoch1.npy").astype(np.int64)
    x = np.log1p(x); x = (x - x.min()) / (x.max() - x.min() + 1e-12)
    tr = pd.read_csv(f"{RAW}/151676_truth.txt", sep=" ", header=0, index_col=0)
    tr.columns = [clean(c) for c in tr.columns]
    layer = pd.to_numeric(tr["layer"], errors="coerce").to_numpy(dtype=float)
    valid = ~np.isnan(layer)
    if valid.sum() != x.shape[0]:
        valid = np.zeros(len(layer), dtype=bool); valid[:x.shape[0]] = True
    labels = layer[valid].astype(float)
    pos = pd.read_csv(f"{RAW}/151676_position.txt", sep=" ", header=0, index_col=0)
    coords = pos.iloc[:, [4, 5]].to_numpy(dtype=float)[valid][:, [1, 0]]
    return x, z, ei[0], ei[1], labels, coords


def load_pairs(pt):
    if pt == "LR":
        lr = pd.read_csv(LR_FILE, sep=r"\s+", engine="python")
        lr.columns = [clean(c) for c in lr.columns]
        df = pd.DataFrame({"A": lr.V4.map(lambda s: clean(s).upper()),
                           "B": lr.V5.map(lambda s: clean(s).upper())})
    else:
        p = pd.read_csv(PPI_FILE, header=None, sep=r"\s+")
        df = pd.DataFrame({"A": p.iloc[:, -2].map(lambda s: clean(s).upper()),
                           "B": p.iloc[:, -1].map(lambda s: clean(s).upper())})
    df = df[(df.A != "") & (df.B != "") & (df.A != "NAN") & (df.B != "NAN")]
    k = df.apply(lambda r: "||".join(sorted([r.A, r.B])), axis=1)
    return df[~k.duplicated()].reset_index(drop=True)


def ridge_perm(Xs, y, alpha=ALPHA, B=NPERM, seed=SEED):
    Xs = Xs.astype(np.float32); n, F = Xs.shape
    yc = (y - y.mean()).astype(np.float32)
    A_ = Xs.T @ Xs + alpha * np.eye(F, dtype=np.float32)
    cA, low = cho_factor(A_, lower=True)
    b = cho_solve((cA, low), Xs.T @ yc).astype(np.float64)
    yp = Xs @ b
    sst = float(np.dot(yc, yc)); rss = float(np.dot(yc - yp, yc - yp))
    r2 = 1 - rss / sst if sst > 0 else 0.0
    rng = np.random.default_rng(seed); counts = np.zeros(F, np.int64); absb = np.abs(b)
    for s in range(0, B, CHUNK):
        m = min(CHUNK, B - s)
        Yp = np.empty((n, m), np.float32)
        for j in range(m):
            Yp[:, j] = yc[rng.permutation(n)]
        BP = cho_solve((cA, low), (Xs.T @ Yp)).astype(np.float32)
        counts += (np.abs(BP) >= absb[:, None]).sum(axis=1)
    return b, (counts + 1.0) / (B + 1.0), r2


def build_samples(group, N, z, u, v, labels, coords, rng):
    if group == "boundary":
        bm = labels[u] != labels[v]; pos_u, pos_v = u[bm], v[bm]
        pool = np.unique(np.concatenate([pos_u, pos_v]))
    else:
        pos_u, pos_v = u, v; pool = np.arange(z.shape[0])
    eset = set()
    for a, b in zip(u.tolist(), v.tolist()):
        eset.add((a, b) if a < b else (b, a))
    tree = cKDTree(coords[pool]); k = min(N, len(pool) - 1)
    _, nn = tree.query(coords[pool], k=k + 1)
    cand = set()
    for i in range(len(pool)):
        for j in nn[i][1:]:
            gi, gj = int(pool[i]), int(pool[j])
            key = (gi, gj) if gi < gj else (gj, gi)
            if key not in eset:
                cand.add(key)
    cand = sorted(cand); n_pos = len(pos_u); n_neg = n_pos * 10
    sel = rng.choice(len(cand), size=n_neg, replace=len(cand) < n_neg)
    nu = np.array([cand[i][0] for i in sel]); nv = np.array([cand[i][1] for i in sel])
    sp = expit(np.sum(z[pos_u] * z[pos_v], axis=1)); sn = expit(np.sum(z[nu] * z[nv], axis=1))
    uu = np.concatenate([pos_u, nu]); vv = np.concatenate([pos_v, nv])
    y = np.concatenate([sp, sn]); yb = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    return uu, vv, y, yb, n_pos, n_neg, len(cand)


def pc_map(model):
    s = {}
    for pc in ["PC0", "PC1"]:
        for g in pd.read_csv(f"{OUT}/G0G1_analysis_CORRECT/top500/{model}/{pc}.csv")["gene"]:
            s.setdefault(str(g).upper().strip(), set()).add(pc)
    return s


def scatter_cells(ax, coords, labels, size=POINT_S, alpha=POINT_ALPHA, colored=True):
    hs = []
    for lv in np.unique(labels):
        m = labels == lv
        if colored:
            lab = "WM" if int(lv) == 0 else f"Layer{int(lv)}"
            col = LAYER_COLORS.get(int(lv), plt.cm.tab10(int(lv) % 10))
            hs.append(ax.scatter(coords[m, 0], coords[m, 1], s=size, c=[col], marker=MARKER,
                                 alpha=alpha, linewidths=0, label=lab))
        else:
            ax.scatter(coords[m, 0], coords[m, 1], s=size, c="gray", marker=MARKER,
                       alpha=0.35, linewidths=0)
    return hs


def axlims(ax, coords):
    vc = ~np.isnan(coords[:, 0]) & ~np.isnan(coords[:, 1])
    xmn, xmx = np.nanmin(coords[vc, 0]), np.nanmax(coords[vc, 0])
    ymn, ymx = np.nanmin(coords[vc, 1]), np.nanmax(coords[vc, 1])
    xp, yp = max(xmx - xmn, 1) * 0.03, max(ymx - ymn, 1) * 0.03
    ax.set_xlim(xmn - xp, xmx + xp); ax.set_ylim(ymn - yp, ymx + yp)
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="boundary")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--gset", default="ge2")
    args = ap.parse_args()
    dst = f"{OUT}/G0G1_{args.group}_{args.gset}_N{args.N}"
    G = set(pd.read_csv(f"{OUT}/G0G1_analysis_CORRECT/G_union_{args.gset}.csv")["gene"].map(
        lambda s: str(s).upper().strip()))
    s2i = {str(r.gene_symbol).upper().strip(): int(r.gene_id)
           for _, r in pd.read_csv(ANNO).iterrows()}
    mk = set(pd.read_csv(MARKERS)["names"].astype(str).str.upper())

    for pair in ["PPI", "LR"]:
        pairs = load_pairs(pair)
        pairs = pairs[pairs.A.isin(G) & pairs.B.isin(G)].reset_index(drop=True)
        pairs["Aid"] = pairs.A.map(s2i); pairs["Bid"] = pairs.B.map(s2i)
        pairs = pairs.dropna().astype({"Aid": int, "Bid": int}).reset_index(drop=True)
        for a in ORDER:
            model = MAP[a]
            outdir = f"{dst}/{pair}/{model}"; os.makedirs(outdir, exist_ok=True)
            x, z, u, v, labels, coords = load_ctx(model)
            rng = np.random.default_rng(SEED)
            uu, vv, y, yb, n_pos, n_neg, n_cand = build_samples(
                args.group, args.N, z, u, v, labels, coords, rng)
            F = len(pairs)
            xb = x[uu].astype(np.float32); xv = x[vv].astype(np.float32)
            X = np.empty((len(uu), F), np.float32)
            for s in range(0, F, 500):
                e = min(s + 500, F)
                Aid = pairs.Aid.values[s:e]; Bid = pairs.Bid.values[s:e]
                X[:, s:e] = xb[:, Aid] * xv[:, Bid] + xb[:, Bid] * xv[:, Aid]
            keep = np.where(X.std(axis=0) >= 1e-12)[0]
            pk = pairs.iloc[keep].reset_index(drop=True); X = X[:, keep]
            Xs = (X - X.mean(0)) / (X.std(0) + 1e-12); del X, xb, xv
            b, p, r2 = ridge_perm(Xs, y); del Xs
            _, q, _, _ = multipletests(p, method="fdr_bh")
            res = pd.DataFrame({"gene_A": pk.A, "gene_B": pk.B, "coef": b,
                                "abs_coef": np.abs(b), "p_value": p, "fdr_p_value": q,
                                "significant": p < 0.05}).sort_values("p_value").reset_index(drop=True)
            res.to_csv(f"{outdir}/151676_cellpair_ABBA_{pair}_results.csv", index=False)
            res[res.p_value < 0.05].to_csv(f"{outdir}/151676_cellpair_ABBA_significant_p0.05.csv", index=False)
            res[res.p_value < 0.01].to_csv(f"{outdir}/151676_cellpair_ABBA_significant_p0.01.csv", index=False)
            pd.DataFrame({"u": uu, "v": vv, "y_binary": yb, "sigmoid_score": y}).to_csv(
                f"{outdir}/151676_cellpair_ABBA_samples.csv", index=False)
            # volcano plot
            fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
            colors = np.where(res.fdr_p_value < 0.05, "red",
                              np.where(res.p_value < 0.05, "orange", "gray"))
            ax.scatter(res.coef, -np.log10(np.clip(res.p_value, 1e-300, None)),
                       c=colors, s=20, alpha=0.7, marker="o")
            ax.axhline(-np.log10(0.05), ls="--", c="gray", lw=1)
            ax.set_xlabel("coef"); ax.set_ylabel("-log10(p)")
            ax.set_title(f"151676 {model} | {pair} | volcano ({args.group} N{args.N} {args.gset})")
            fig.tight_layout(); fig.savefig(f"{outdir}/151676_cellpair_ABBA_volcano_{pair}.png",
                                            bbox_inches="tight", dpi=150); plt.close(fig)
            # genePC table
            pcm = pc_map(model)
            rows_ = []
            for _, r in res.iterrows():
                ga, gb = str(r.gene_A).upper(), str(r.gene_B).upper()
                sa, sb = pcm.get(ga, set()), pcm.get(gb, set())
                rows_.append({"gene_A": r.gene_A, "gene_B": r.gene_B,
                              "gene_A_PCs": ",".join(sorted(sa)) or "none",
                              "gene_B_PCs": ",".join(sorted(sb)) or "none",
                              "gene_A_inPC0": int("PC0" in sa), "gene_A_inPC1": int("PC1" in sa),
                              "gene_B_inPC0": int("PC0" in sb), "gene_B_inPC1": int("PC1" in sb)})
            pd.DataFrame(rows_).to_csv(f"{outdir}/151676_cellpair_{pair}_genePC.csv", index=False)
            # summary
            sig = res[res.p_value < 0.05]
            gs_ = set(sig.gene_A.astype(str).str.upper()) | set(sig.gene_B.astype(str).str.upper())
            def hit(thr):
                s = res[res.p_value < thr]
                gset = set(s.gene_A.astype(str).str.upper()) | set(s.gene_B.astype(str).str.upper())
                return len(gset & mk)
            with open(f"{outdir}/summary.txt", "w") as f:
                f.write(f"model={model}  pair={pair}  group={args.group}  N={args.N}  G={args.gset}\n")
                f.write(f"n_pairs_in_G={F}  n_features_used={len(pk)}\n")
                f.write(f"n_samples={len(uu)} (pos={n_pos}, neg={n_neg}, candidates={n_cand})\n")
                f.write(f"R2={r2:.4f}\n")
                f.write(f"p<0.1: {int((res.p_value<0.1).sum())}  p<0.05: {int((res.p_value<0.05).sum())}  "
                        f"p<0.01: {int((res.p_value<0.01).sum())}  q<0.05: {int((res.fdr_p_value<0.05).sum())}\n")
                f.write(f"marker genes hit (this model): p<0.1={hit(0.1)}  p<0.05={hit(0.05)}  p<0.01={hit(0.01)}\n")
            print(f"  [{pair}/{a}] F={F} n={len(uu)} R2={r2:.3f} saved", flush=True)

    # ---- PC edge attribution (2PC) + figures ----
    for a in ORDER:
        model = MAP[a]
        pcdir = f"{dst}/PC/{model}"; os.makedirs(pcdir, exist_ok=True)
        x, z, u, v, labels, coords = load_ctx(model)
        bm = labels[u] != labels[v]
        bnodes = np.unique(np.concatenate([u[bm], v[bm]]))
        zp = PCA(n_components=2, random_state=0).fit_transform(z[bnodes])
        zfull = np.zeros((z.shape[0], 2)); zfull[bnodes] = zp
        imp = np.abs(zfull[u]) + np.abs(zfull[v])          # GradAbs
        np.save(f"{pcdir}/151676_edge_z_attr_boundary_GradAbs_2PC.npy", imp)
        segs = np.stack([coords[u[bm]], coords[v[bm]]], axis=1)
        vals = imp[bm]
        vmin, vmax = float(vals.min()), float(vals.max())
        # color version (global normalization)
        fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=200)
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        for i, ax in enumerate(axes):
            ax.add_collection(LineCollection(segs, colors=plt.cm.Greys(norm(imp[bm, i])),
                                             linewidths=1.2, alpha=0.85))
            hs = scatter_cells(ax, coords, labels, colored=True)
            ax.legend(handles=hs, fontsize=8, loc="best", framealpha=0.6)
            axlims(ax, coords); ax.set_title(f"PC{i}", fontsize=12)
        sm = plt.cm.ScalarMappable(cmap=plt.cm.Greys, norm=norm); sm.set_array([])
        fig.colorbar(sm, ax=axes, shrink=0.7, pad=0.02).set_label("Edge importance")
        fig.suptitle(f"{model} boundary: 2 PCs edge importance (GradAbs)", fontsize=14)
        fig.savefig(f"{pcdir}/151676_boundary_edges_all_2PCs_GradAbs.png", bbox_inches="tight", dpi=200)
        fig.savefig(f"{pcdir}/151676_boundary_edges_all_2PCs_GradAbs.pdf", bbox_inches="tight")
        plt.close(fig)
        # grayscale version (each PC normalized separately)
        fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=200)
        for i, ax in enumerate(axes):
            pv = imp[bm, i]
            nrm = plt.Normalize(vmin=float(pv.min()), vmax=float(pv.max() + 1e-12))
            ax.add_collection(LineCollection(segs, colors=plt.cm.Greys(nrm(pv)),
                                             linewidths=1.2, alpha=0.85))
            scatter_cells(ax, coords, labels, colored=False)
            axlims(ax, coords); ax.set_title(f"PC{i}", fontsize=13)
        sm = plt.cm.ScalarMappable(cmap=plt.cm.Greys, norm=plt.Normalize(0, 1)); sm.set_array([])
        fig.colorbar(sm, ax=axes, shrink=0.7, pad=0.02).set_label("Edge importance")
        fig.suptitle(f"{model} boundary: 2 PCs edge importance (gray)", fontsize=14)
        fig.savefig(f"{pcdir}/151676_boundary_edges_all_2PCs_GradAbs_gray.png", bbox_inches="tight", dpi=200)
        fig.savefig(f"{pcdir}/151676_boundary_edges_all_2PCs_GradAbs_gray.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  [PC/{a}] 2PC edge attribution + figures saved", flush=True)
    print("\ndone ->", dst)


if __name__ == "__main__":
    main()
