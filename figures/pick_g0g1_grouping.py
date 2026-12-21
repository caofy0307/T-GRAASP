# -*- coding: utf-8 -*-
"""Determine the G0/G1 grouping (whether PL needs flipping) for new attribution results."""
r"""
# Determine the G0/G1 grouping (whether PL needs flipping) for a new batch of attribution results.

## Background
The G0/G1 grouping (which model's which PC goes into which group) was originally decided **by eye** on the PC×PC similarity heatmap.
PL needs flipping on 76 (`G0={PL:PC1,...}`), and **not** on 73 (`G0={PL:PC0,...}`) — because
the order and sign of the PCA basis are arbitrary across different samples/models, so "flip or not" must be re-determined every time.

## Metric (identical to corr_12x12_boundary_edges / plot_pc_similarity_edges.py)
- Variable = the [edge importance] `|z_pca[u]| + |z_pca[v]|` of 4 models × the first n PCs
- Observation = the same batch of **cross-layer boundary edges** (aligned across models by undirected edge key)
- PCA is fit only on the z of [boundary nodes] (boundary definition; z_pca of non-boundary nodes is set to 0)
- Similarity = Pearson r along these edges

Criterion = the **separation = within-group mean r − between-group mean r** of each grouping, take the larger.

## Output
- Screen: 12-PC correlation matrix + within/between/separation of both groupings + which PC0/PC1 of PL each most resembles
- `{dst}/pc_edgecorr_matrix.csv` (12×12 matrix, for the record)
Usage:
  python pick_g0g1_grouping.py --attrib-root ../tmp_out --sample 151673 \
      --models 4sample_PL,4sample_P,4sample_DL,4sample_D
  python pick_g0g1_grouping.py --attrib-root ../tmp_out --sample 151676 \
      --models best_model_edge_y_MT_76,best_model_edge_noy_test_76,best_model_knn_y_run,best_model_knn_noy_test
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

RAW = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw"
ORDER = ["PL", "P", "DL", "D"]
ABBR = {"edge_y": "PL", "edge_noy": "P", "knn_y": "DL", "knn_noy": "D",
        "4sample_PL": "PL", "4sample_P": "P", "4sample_DL": "DL", "4sample_D": "D"}


def clean(c):
    return str(c).strip().strip('"').strip("'")


def load_ctx(attrib_root, sample, model):
    """Read one attribution directory → (z, u, v, labels)."""
    d = os.path.join(attrib_root, f"attribution_{sample}_{model}")
    z = np.load(f"{d}/node_embedding_z_run1_epoch1.npy").astype(np.float64)
    ei = np.load(f"{d}/pos_edge_index_run1_epoch1.npy").astype(np.int64)
    tr = pd.read_csv(f"{RAW}/{sample}_truth.txt", sep=" ", header=0, index_col=0)
    tr.columns = [clean(c) for c in tr.columns]
    raw = pd.to_numeric(tr["layer"], errors="coerce").to_numpy(dtype=float)
    valid = ~np.isnan(raw)
    if valid.sum() != z.shape[0]:                     # fallback: consistent with the main pipeline
        valid = np.zeros(len(raw), dtype=bool); valid[:z.shape[0]] = True
    return z, ei[0], ei[1], raw[valid].astype(float)


def ekey(a, b):
    a, b = int(a), int(b)
    return (a, b) if a <= b else (b, a)


def build_matrix(attrib_root, sample, models, n_pc=3, fit="allcells"):
    """Return (12×12 correlation matrix, number of boundary edges). Variable order = 4 models × PC0..PC(n-1).

    fit:
      allcells (default, consistent with the pipeline G0/G1 definition): PCA fit on boundary nodes → transform to all cells
      boundary                                                          : PCA fit on boundary nodes, z_pca of non-boundary nodes set to 0
      all                                                               : PCA fit on all cells
    """
    per, ref_keys = {}, None
    for ab, model in zip(ORDER, models):
        z, u, v, lab = load_ctx(attrib_root, sample, model)
        bm = lab[u] != lab[v]
        fit_nodes = np.unique(np.concatenate([u[bm], v[bm]]))
        p = PCA(n_components=0.90, random_state=0)
        if fit == "boundary":
            sc = p.fit_transform(z[fit_nodes])
            zp = np.zeros((z.shape[0], sc.shape[1]))   # non-boundary nodes set to 0
            zp[fit_nodes] = sc
        elif fit == "allcells":
            p.fit(z[fit_nodes])
            zp = p.transform(z)                        # all cells get PC scores
        else:
            zp = p.fit_transform(z)
        imp = np.abs(zp[u]) + np.abs(zp[v])
        if ref_keys is None:
            ref_keys = [ekey(u[i], v[i]) for i in np.where(bm)[0]]
        k2r = {ekey(u[i], v[i]): i for i in range(len(u))}
        per[ab] = imp[np.array([k2r[k] for k in ref_keys], int), :][:, :n_pc]
        print(f"  {ab:3s} ({model}): k={zp.shape[1]}  boundary nodes {len(fit_nodes)}")
    cols = [f"{ab}-PC{i}" for ab in ORDER for i in range(n_pc)]
    X = np.column_stack([per[ab][:, i] for ab in ORDER for i in range(n_pc)])
    return pd.DataFrame(np.corrcoef(X, rowvar=False), index=cols, columns=cols), len(ref_keys)


def evaluate(S, flip, tag):
    """Within/between/separation. flip=True means PL is flipped to PC1 (the 76 convention)."""
    pl0, pl1 = ("PC1", "PC0") if flip else ("PC0", "PC1")
    g0 = [f"PL-{pl0}"] + [f"{a}-PC0" for a in ["P", "DL", "D"]]
    g1 = [f"PL-{pl1}"] + [f"{a}-PC1" for a in ["P", "DL", "D"]]
    win = [S.loc[a, b] for g in (g0, g1) for i, a in enumerate(g) for b in g[i + 1:]]
    bet = [S.loc[a, b] for a in g0 for b in g1]
    print(f"   {tag:34s} within={np.mean(win):+.3f}  between={np.mean(bet):+.3f}  "
          f"separation={np.mean(win)-np.mean(bet):+.3f}")
    return np.mean(win) - np.mean(bet), g0, g1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attrib-root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                          "..", "tmp_out"))
    ap.add_argument("--sample", required=True)
    ap.add_argument("--models", required=True,
                    help="Comma-separated 4 attribution directory suffixes, order = PL,P,DL,D")
    ap.add_argument("--n_pc", type=int, default=3)
    ap.add_argument("--fit", choices=["allcells", "boundary", "all"], default="allcells",
                    help="PCA definition; default allcells (consistent with the pipeline G0/G1 definition)")
    ap.add_argument("--dst", default="/tmp")
    args = ap.parse_args()

    models = args.models.split(",")
    if len(models) != 4:
        raise SystemExit("Must provide 4 models (PL,P,DL,D)")
    print(f"=== sample={args.sample}  fit={args.fit}  attrib-root={args.attrib_root} ===")
    S, n_edge = build_matrix(args.attrib_root, args.sample, models, args.n_pc, args.fit)
    print(f"\nboundary edges n={n_edge}   correlation matrix ({4*args.n_pc} variables):")
    print(S.round(2).to_string())
    off = S.values[~np.eye(len(S), dtype=bool)]
    print(f"\noff-diagonal r median={np.median(off):.3f}")
    print("\n— two groupings —")
    sep_flip, _, _ = evaluate(S, True, "flip PL (G0={PL:PC1,...})")
    sep_nof, g0, g1 = evaluate(S, False, "no flip (G0={PL:PC0,...})")
    print(f"\n  PL-PC0 most resembles: " + ", ".join(f"{k}({v:+.2f})" for k, v in
          S.loc["PL-PC0"].drop("PL-PC0").sort_values(ascending=False).head(3).items()))
    print(f"  PL-PC1 most resembles: " + ", ".join(f"{k}({v:+.2f})" for k, v in
          S.loc["PL-PC1"].drop("PL-PC1").sort_values(ascending=False).head(3).items()))
    flip = sep_flip > sep_nof
    print(f"\n  ==> conclusion: {'flip PL' if flip else 'no flip PL'}"
          f"({max(sep_flip, sep_nof):+.3f} vs {min(sep_flip, sep_nof):+.3f})")
    pl_g0, pl_g1 = (1, 0) if flip else (0, 1)
    g0_pc = {a: (pl_g0 if a == "PL" else 0) for a in ORDER}
    g1_pc = {a: (pl_g1 if a == "PL" else 1) for a in ORDER}
    print(f"  ==> corresponding constants: G0_PC={g0_pc}  G1_PC={g1_pc}")
    os.makedirs(args.dst, exist_ok=True)
    out = os.path.join(args.dst, f"pc_edgecorr_matrix_{args.sample}.csv")
    S.round(8).to_csv(out)
    print(f"\nmatrix saved: {out}")


if __name__ == "__main__":
    main()
