"""GBM gene-pair plots: box by cluster (--mode cluster) or by interface (--mode interface)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

KIT = Path(__file__).resolve().parent.parent
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))


def load_ctx(sample, raw, key):
    X = pd.read_csv(raw / f"{sample}_hvg_sp_data.txt", sep=r"\s+", header=0, index_col=0)
    X.index = [str(g).strip().strip('"').strip("'") for g in X.index]
    meta = pd.read_csv(raw / f"{sample}_meta_sp.txt", sep=r"\s+", header=0, index_col=0)
    meta.columns = [str(c).strip().strip('"').strip("'") for c in meta.columns]
    lab_all = pd.to_numeric(meta[key], errors="coerce").to_numpy(float)
    v = ~np.isnan(lab_all)
    lab = lab_all[v].astype(int)
    V = X.values[:, v].astype(np.float64)          # [F, N]
    return X.index, V, lab


def parse_pairs(tokens, g2i):
    """Gene names may contain hyphens (HLA-DRB5); disambiguate using the gene set."""
    out = []
    for tok in tokens:
        tok = tok.strip()
        hit = None
        for i in range(1, len(tok)):
            if tok[i] != "-":
                continue
            a, b = tok[:i].upper(), tok[i + 1:].upper()
            if a in g2i and b in g2i:
                hit = (a, b)
                break
        if hit is None:
            i = tok.rfind("-")
            hit = (tok[:i].upper(), tok[i + 1:].upper()) if i > 0 else None
        if hit:
            out.append(hit)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Plot GBM gene pairs (stratified by cluster / by interface)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--mode", default="cluster", choices=["cluster", "interface"])
    ap.add_argument("--sample", default="P1")
    ap.add_argument("--raw_dir", default="/myproject/soft_final/T-GRAASP/T-GRAASP/data")
    ap.add_argument("--label_col", default="integrated_snn_res.0.4")
    ap.add_argument("--attrib_dir", default=None,
                    help="Attribution directory (contains pos_edge_index_*.npy); default runs_tgraasp/explain/{S}/attribution_{S}_D")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--genes", default="",
                    help="Comma-separated gene pairs; mutually exclusive with --genes-file")
    ap.add_argument("--genes-file", default="",
                    help="CSV with gene_A/gene_B columns (e.g. selected_MERGED.csv)")
    ap.add_argument("--topn", type=int, default=12, help="Take the first N pairs from --genes-file")
    ap.add_argument("--cluster_a", type=int, default=5, help="interface mode: source cluster")
    ap.add_argument("--cluster_b", type=int, default=13, help="interface mode: target cluster")
    ap.add_argument("--n_bins", type=int, default=5, help="interface mode: number of w bins")
    ap.add_argument("--k", type=int, default=30, help="Number of Gaussian-kernel neighbors")
    ap.add_argument("--sigma_mult", type=float, default=2.0)
    ap.add_argument("--min_n", type=int, default=20, help="Minimum edges per bin; smaller bins are merged")
    ap.add_argument("--max_layers", type=int, default=16,
                    help="Max layers to plot (top N by edge count). 43 layers would crowd the x axis")
    ap.add_argument("--norm", default="pair_mean",
                    choices=["none", "pair_mean", "edge_count"],
                    help="Statistic used for highlighting:\n"
                         "  none       — use mean(W) directly. ⚠️ it is confounded by two things:\n"
                         "                (a) large clusters have more edges (C4=1043 spots is naturally high)\n"
                         "                (b) the magnitude of W depends on gene expression level (high-expression pairs tend to be high everywhere)\n"
                         "  pair_mean  — mean(W) minus **the pair's own mean across all layers** (default).\n"
                         "                scale-free; answers 'relative to its own average, in which layer is this pair stronger'\n"
                         "  edge_count — subtract the layer baseline of random gene pairs (sensitive to expression-level differences; use with caution)")
    args = ap.parse_args(argv)

    raw = Path(args.raw_dir)
    sample = args.sample
    adir = Path(args.attrib_dir) if args.attrib_dir else \
        Path("runs_tgraasp/explain") / sample / f"attribution_{sample}_D"
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs_v3/pair_boxplots")
    out_dir.mkdir(parents=True, exist_ok=True)

    genes, V, lab = load_ctx(sample, raw, args.label_col)
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    ei = np.load(adir / "pos_edge_index_run1_epoch1.npy").astype(np.int64)
    u, w = ei[0], ei[1]
    lu, lw = lab[u], lab[w]

    # ---- candidate pairs ----
    if args.genes_file:
        gf = pd.read_csv(args.genes_file)
        toks = [f"{a}-{b}" for a, b in zip(gf.gene_A, gf.gene_B)][:args.topn]
    else:
        toks = [t.strip() for t in args.genes.split(",") if t.strip()]
    pairs = parse_pairs(toks, g2i)
    pairs = [(a, b) for a, b in pairs if a in g2i and b in g2i]
    print(f"[box] {sample}  {len(u)} model edges  clusters {sorted(set(lab))}")
    print(f"[box] {len(pairs)} pairs to plot: " + ", ".join(f"{a}-{b}" for a, b in pairs))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def W_of(ga, gb, idx):
        a, b = g2i[ga], g2i[gb]
        uu, ww = u[idx], w[idx]
        return V[a, uu] * V[b, ww] + V[b, uu] * V[a, ww]

    # ================= A: stratified by cluster / cluster-pair =================
    if args.mode == "cluster":
        # edge -> stratification key: (c,c) within a cluster, (lo,hi) across clusters
        lo = np.minimum(lu, lw); hi = np.maximum(lu, lw)
        key = lo * 1000 + hi
        uniq = sorted(set(key.tolist()))
        # keep only layers with enough edges
        cnt = pd.Series(key).value_counts()
        keep = [k for k in uniq if cnt[k] >= args.min_n]
        # 43 layers would crowd the x-axis labels; take the top max_layers by edge count
        if len(keep) > args.max_layers:
            keep = sorted(keep, key=lambda k: -cnt[k])[:args.max_layers]
            keep = sorted(keep)
        lab_of = {k: (f"C{k//1000}-C{k%1000}" if k // 1000 != k % 1000 else f"C{k//1000}")
                  for k in keep}
        print(f"[box] A: kept {len(keep)} layers (edges >= {args.min_n})")

        # ---- layer baseline ----
        # Large clusters naturally have more edges and higher mean W (empirically the top
        # layers are almost always C4/C8, which have 1043/1088 spots respectively). So
        # "which layer has the highest W" is largely just "which cluster is largest".
        # With norm=edge_count, estimate a per-layer baseline meanW from **a random sample
        # of gene pairs**, then subtract it from the target pair's layer means — yielding
        # selectivity "relative to the baseline".
        baseline = None
        if args.norm == "edge_count":
            rng = np.random.default_rng(42)
            n_bg = 200
            bg_idx = rng.choice(len(genes), size=(n_bg, 2), replace=True)
            bg_idx = bg_idx[bg_idx[:, 0] != bg_idx[:, 1]]
            acc = {k: [] for k in keep}
            for a, b in bg_idx:
                Wb = V[a, u] * V[b, w] + V[b, u] * V[a, w]
                for k in keep:
                    Wk = Wb[key == k]
                    Wk = Wk[Wk > 0]
                    if Wk.size >= 5:
                        acc[k].append(float(Wk.mean()))
            baseline = {k: float(np.mean(v)) if v else 0.0 for k, v in acc.items()}
            print(f"[box] layer baseline estimated ({len(bg_idx)} random gene pairs)")

        ncol = 3
        nrow = int(np.ceil(len(pairs) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.6 * nrow), dpi=200)
        axes = np.atleast_1d(axes).ravel()
        rows = []
        for pi, (ga, gb) in enumerate(pairs):
            ax = axes[pi]
            W = W_of(ga, gb, np.arange(len(u)))
            data, labs, tops = [], [], []
            for k in keep:
                Wk = W[key == k]
                Wk = Wk[Wk > 0]
                if Wk.size < 5:
                    continue
                data.append(np.log1p(Wk)); labs.append(lab_of[k])
                m = float(Wk.mean())
                tops.append(m - baseline[k] if baseline else m)
            if not data:
                ax.set_visible(False); continue
            if args.norm == "pair_mean":
                # Use the pair's own cross-layer mean as reference — scale-free, removes the effect of gene expression level.
                mu = float(np.mean(tops))
                tops = [t - mu for t in tops]
            colors = ["#D62728" if t == max(tops) else "#7F7F7F" for t in tops]
            bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                            medianprops=dict(color="black", lw=1.2),
                            whiskerprops=dict(color="0.4"), capprops=dict(color="0.4"))
            for bx, c in zip(bp["boxes"], colors):
                bx.set_facecolor(c); bx.set_alpha(0.75)
            ax.set_xticklabels(labs, rotation=90, fontsize=6)
            ax.set_ylabel("log1p(W)  (W>0)", fontsize=8)
            srt = sorted(tops, reverse=True)
            margin = (srt[0] - srt[1]) if len(srt) >= 2 else np.nan
            top_i = int(np.argmax(tops))
            unit = {"pair_mean": "ΔmeanW(rel. to pair mean)",
                    "edge_count": "ΔmeanW(global baseline)"}.get(args.norm, "meanW")
            ax.set_title(f"{ga}×{gb}   [{args.norm}]\ntop={labs[top_i]}  "
                         f"{unit}={tops[top_i]:.4f}  margin={margin:.2e}", fontsize=8)
            rows.append({"pair": f"{ga}×{gb}", "top": labs[top_i],
                         f"top_{unit}": tops[top_i], "margin": margin,
                         "n_layers": len(data), "norm": args.norm})
        for j in range(len(pairs), len(axes)):
            axes[j].set_visible(False)
        fig.tight_layout()
        tag = f"{sample}_cluster_box"
        fig.savefig(out_dir / f"{tag}.png", bbox_inches="tight", dpi=200)
        fig.savefig(out_dir / f"{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
        pd.DataFrame(rows).to_csv(out_dir / f"{tag}.csv", index=False)
        print(f"[box] -> {out_dir / tag}.png / .pdf / .csv")
        d = pd.DataFrame(rows)
        print(d.to_string(index=False))
        tiny = d[d.margin <= 1e-6]
        if len(tiny):
            print(f"[box] ⚠️ {len(tiny)} pairs have top tied with runner-up; the dark-color difference is unreliable: "
                  + ", ".join(tiny.pair))

    # ================= B: stratified by interface (w_B) =================
    else:
        from scipy.spatial import cKDTree
        pos = pd.read_csv(raw / f"{sample}_position_sp.txt", sep=r"\s+",
                          header=0, index_col=0)
        pos.columns = [str(c).strip().strip('"').strip("'") for c in pos.columns]
        XY = pos.iloc[:, [3, 4]].to_numpy(float)
        kq = min(args.k, len(lab) - 1)
        d, nn = cKDTree(XY).query(XY, k=kq + 1)
        nn = nn[:, 1:]; dd = d[:, 1:]
        sigma = args.sigma_mult * np.median(dd[:, 0])
        K = np.exp(-0.5 * (dd / sigma) ** 2)

        A, B = args.cluster_a, args.cluster_b
        src = np.where(lab == A)[0]
        is_b = (lab[nn[src]] == B).astype(float)
        wB = (K[src] * is_b).sum(axis=1) / (K[src].sum(axis=1) + 1e-12)
        print(f"[box] B: C{A} has {len(src)} cells; w_C{B} "
              f"min={wB.min():.3f} median={np.median(wB):.3f} max={wB.max():.3f}")

        # bin by quantile (keeps edge counts per bin roughly equal)
        qs = np.quantile(wB, np.linspace(0, 1, args.n_bins + 1))
        qs[0], qs[-1] = -np.inf, np.inf
        bins = np.digitize(wB, qs[1:-1])
        # source cell -> edge index (either endpoint may be in src; take either)
        src_set = {int(x): i for i, x in enumerate(src)}
        eA = np.where(np.isin(u, src) | np.isin(w, src))[0]
        eb = []
        for e in eA:
            i = src_set.get(int(u[e]), src_set.get(int(w[e]), None))
            if i is not None:
                eb.append(bins[i])
            else:
                eb.append(-1)
        eb = np.array(eb)

        ncol = 3
        nrow = int(np.ceil(len(pairs) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.6 * nrow), dpi=200)
        axes = np.atleast_1d(axes).ravel()
        rows = []
        for pi, (ga, gb) in enumerate(pairs):
            ax = axes[pi]
            W = W_of(ga, gb, eA)
            data, labs, means = [], [], []
            for bi in range(args.n_bins):
                Wb = W[(eb == bi) & (W > 0)]
                if Wb.size < 5:
                    continue
                data.append(np.log1p(Wb))
                m = wB[bins == bi].mean()
                labs.append(f"w={m:.2f}\nn={Wb.size}")
                means.append(float(Wb.mean()))
            if len(data) < 2:
                ax.set_visible(False); continue
            colors = ["#D62728" if m == max(means) else "#7F7F7F" for m in means]
            bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                            medianprops=dict(color="black", lw=1.2),
                            whiskerprops=dict(color="0.4"), capprops=dict(color="0.4"))
            for bx, c in zip(bp["boxes"], colors):
                bx.set_facecolor(c); bx.set_alpha(0.75)
            ax.set_xticklabels(labs, rotation=0, fontsize=7)
            ax.set_ylabel("log1p(W)  (W>0)", fontsize=8)
            # trend: highest bin vs lowest bin
            trend = means[-1] - means[0]
            ax.set_title(f"{ga}×{gb}  (C{A} cells stratified by w_C{B})\n"
                         f"highest bin − lowest bin meanW = {trend:+.5f}", fontsize=8)
            rows.append({"pair": f"{ga}×{gb}", "meanW_low": means[0],
                         "meanW_high": means[-1], "trend": trend,
                         "n_bins_used": len(data)})
        for j in range(len(pairs), len(axes)):
            axes[j].set_visible(False)
        fig.tight_layout()
        tag = f"{sample}_interface_C{A}vC{B}_box"
        fig.savefig(out_dir / f"{tag}.png", bbox_inches="tight", dpi=200)
        fig.savefig(out_dir / f"{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
        pd.DataFrame(rows).to_csv(out_dir / f"{tag}.csv", index=False)
        print(f"[box] -> {out_dir / tag}.png / .pdf / .csv")
        print(pd.DataFrame(rows).to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
