# -*- coding: utf-8 -*-
"""Layer-profile heatmaps / waterfall plots for the selected gene pairs."""
r"""
# Layer-profile heatmaps / waterfall plots: how the box-plot gene pairs behave across each layer pair

Question: **for the gene pairs we selected for box plots (PPI top50 / all LR), which layer (pairs) do their signals mainly land on?**

## 0. Data structure and key facts
- 3431 cells, each with a layer label (0=WM, 1..6)
- each model's graph has 13414 edges; **positive samples = all 13414 graph edges, negative samples = 10× non-edge pairs from all-cell kNN(250) (134140 pairs)**
- assign each edge to a **layer pair** by the layers of its two endpoints (undirected: take (min,max))
- measured (PL model):
  - among positive edges **92.8% are within-layer** (12442), 7.2% cross-layer (972 = boundary edges)
  - only **13 layer pairs** have non-empty positive samples: 7 within-layer + 6 adjacent cross-layer (WM-L6, L1-L2, L2-L3, L3-L4, L4-L5, L5-L6)
  - negative samples are 51.7% / 48.3% within/cross-layer —— **very far from the positive samples**
  -> therefore we **must compare stratified by layer pair** (pos vs neg within the same layer pair), otherwise we measure "layer-composition difference" rather than a "layer effect"

## 1. Column layout
`[WM, L1, L2, L3, L4, L5, L6]` (7 within-layer) + `[WM-L6, L1-L2, L2-L3, L3-L4, L4-L5, L5-L6]` (6 cross-layer),
with a vertical line drawn between the two blocks. Only cells with non-empty positive samples are used (columns adapt; the boundary basis leaves only the 6 cross-layer columns).

## 2. The six metrics (`--metrics` optional)
| key | formula (within cell) | meaning |
|---|---|---|
| `meanW_pos` | mean W over positive edges | how strong this edge is in that layer pair (non-negative, sequential colormap) |
| `dMeanW` | mean W_pos − mean W_neg | **discriminability**: how much stronger real edges are than random pairs (recommended main figure) |
| `cohend` | (mean_pos − mean_neg) / sd_pooled | standardized effect size, robust to uneven sample sizes |
| `dFracWpos` | frac(W>0\|pos) − frac(W>0\|neg) | the **occurrence-probability** dimension (a different thing from strength) |
| `betaW` | \|β\| × mean W_pos | contribution tied to the model coefficient (β from that model's results.csv) |
| `dMeanW_rowz` | z-score `dMeanW` row-wise (across the 13 layer pairs) | **layer specificity**: remove "how strong this pair is overall" and keep only relative preference |

> Note: `y = σ(zᵤᵀz)` cannot be a per-pair metric —— it depends only on z, not on the gene pair, so all rows are identical within a model.

## 3. Statistics
- within each cell: **Mann–Whitney (W of pos vs neg)** -> p; then **BH-FDR** over the whole matrix
  (`dFracWpos` runs the same test on the 0/1 indicator of W>0)
- every figure is produced in **two versions**: the `..._p` version marks cells with `*` (`*<0.05, **<0.01, ***<0.001`, after FDR),
  plus a numeric-only version without stars
- ⚠ pseudoreplication: the same cell appears in many edges, so edge-level p-values are optimistic (noted on the figure)

## 4. Figure types
- **heatmap**: rows = gene pairs, columns = layer pairs
  - single model: rows = that model's selected pairs (PPI 50 / all LR)
  - merged: rows = the **union** of the 4 models' selected pairs (PPI 69 / LR 31), columns = **4 models × 13 layer pairs** (grouped, with separators)
- **waterfall**: x = 13 layer pairs, bar height = the mean metric over all selected pairs in that scope (error bar = SEM), sorted by bar height descending
  - single model: one group of bars + each bar marks that layer pair's significance
  - merged: grouped bars for the 4 models (4 colors), x ordered by the four-model mean descending

## 5. Output
```
{OUT}/layer_profile_all_ge2ac_N250/{PPI|LR}/
    heatmap/{PL,P,DL,D}/{metric}[_p].png|.pdf
    heatmap/merged/{metric}[_p].png|.pdf
    waterfall/{PL,P,DL,D}/{metric}[_p].png|.pdf
    waterfall/merged/{metric}[_p].png|.pdf
    tables/layerpair_sample_sizes.csv                     # positive/negative sample count per layer pair
    tables/{scope}_{metric}_values.csv / _pvalues.csv     # value matrix and BH-FDR q
```
Usage:
```bash
python layer_profile_plots.py                       # all metrics × all scopes × PPI/LR
python layer_profile_plots.py --metrics dMeanW --pairs PPI   # run only one metric, one type
```
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

import allcellsG_pipeline as P        # reuse the validated context-reading and sampling functions

# dataset scenario: --sample {151676,151673}; if not specified, use 151676 (identical to before the change).
# must switch before `OUT = P.OUT`, otherwise all constants below would stay on the 76 path.
_PRE = argparse.ArgumentParser(add_help=False)
_PRE.add_argument("--sample", default="151676", choices=sorted(P.SCENARIOS))
P.apply_scenario(_PRE.parse_known_args()[0].sample)

SAMPLE_ID = P.SAMPLE_ID
OUT = P.OUT
CFG = "G0G1_all_ge2ac_N250"           # the config that produced the box plots
CFG_TAG = "all_ge2ac_N250"            # config name in the merged table
DST_ROOT = f"{OUT}/layer_profile_{CFG_TAG}"
LAYER_NAMES = {0: "WM", 1: "L1", 2: "L2", 3: "L3", 4: "L4", 5: "L5", 6: "L6"}
METRICS = ["meanW_pos", "dMeanW", "cohend", "dFracWpos", "betaW", "dMeanW_rowz"]
MODELS = [(ab, P.MAP[ab]) for ab in P.ORDER]      # the 4 model directory names switched by --sample
GROUP, N_NEG, SEED = "all", 250, 42


# ============================================================================
# layer pairs
# ============================================================================
def layer_pair_key(a, b, labels):
    """Map each edge to a layer-pair code (0..48): undirected, lo*7+hi of the sorted (min,max)."""
    la, lb = labels[a].astype(int), labels[b].astype(int)
    lo, hi = np.minimum(la, lb), np.maximum(la, lb)
    return lo * 7 + hi


def layer_pair_columns(key_pos):
    """Column order: first the within-layer cells with non-empty positive samples (in layer order), then the non-empty cross-layer cells (in (lo,hi) order).

    Returns (codes, labels): codes is a list of lo*7+hi, labels are column names like 'WM', 'L1-L2'.
    """
    cnt = np.bincount(key_pos, minlength=49)
    diag = [i * 7 + i for i in range(7) if cnt[i * 7 + i] > 0]
    off = [i * 7 + j for i in range(7) for j in range(i + 1, 7) if cnt[i * 7 + j] > 0]
    codes = diag + off
    labs = []
    for c in codes:
        lo, hi = divmod(c, 7)
        labs.append(LAYER_NAMES[lo] if lo == hi else f"{LAYER_NAMES[lo]}-{LAYER_NAMES[hi]}")
    return codes, labs, len(diag)


# ============================================================================
# statistics for each gene pair × each layer pair
# ============================================================================
def pair_layer_stats(x, ia, ib, u_pos, v_pos, u_neg, v_neg, key_pos, key_neg, codes):
    """Compute the statistics of one gene pair over each layer pair.

    W = x_u[A]·x_v[B] + x_u[B]·x_v[A] (AB+BA interaction strength)
    Returns dict: meanW_pos / meanW_neg / sd_pos / sd_neg / frac_pos / frac_neg / n_pos / n_neg / p
    (p is the within-cell pos vs neg Mann–Whitney; dFrac also uses W itself,
      callers can use the frac_* columns directly for "occurrence probability")
    """
    Wp = x[u_pos, ia] * x[v_pos, ib] + x[u_pos, ib] * x[v_pos, ia]
    Wn = x[u_neg, ia] * x[v_neg, ib] + x[u_neg, ib] * x[v_neg, ia]
    out = {k: np.full(len(codes), np.nan) for k in
           ("meanW_pos", "meanW_neg", "sd_pos", "sd_neg", "frac_pos", "frac_neg",
            "n_pos", "n_neg", "p")}
    for ci, c in enumerate(codes):
        mp = key_pos == c; mn = key_neg == c
        wp, wn = Wp[mp], Wn[mn]
        out["n_pos"][ci] = wp.size; out["n_neg"][ci] = wn.size
        if wp.size == 0:
            continue
        out["meanW_pos"][ci] = wp.mean()
        out["sd_pos"][ci] = wp.std(ddof=1) if wp.size > 1 else 0.0
        out["frac_pos"][ci] = float((wp > 0).mean())
        if wn.size:
            out["meanW_neg"][ci] = wn.mean()
            out["sd_neg"][ci] = wn.std(ddof=1) if wn.size > 1 else 0.0
            out["frac_neg"][ci] = float((wn > 0).mean())
            out["p"][ci] = mannwhitneyu(wp, wn, alternative="two-sided")[1]
    return out


def metrics_from_stats(st, beta):
    """Derive the six metric matrices from the statistics (length = number of layer pairs):
    meanW_pos / dMeanW / cohend / dFracWpos / betaW / dMeanW_rowz (the last is computed across the whole row)."""
    n_p, n_n = st["n_pos"], st["n_neg"]
    sd_pool = np.sqrt((st["sd_pos"] ** 2 * np.maximum(n_p - 1, 1) +
                       st["sd_neg"] ** 2 * np.maximum(n_n - 1, 1)) /
                      np.maximum(n_p + n_n - 2, 1))
    d_mean = st["meanW_pos"] - st["meanW_neg"]
    out = {
        "meanW_pos": st["meanW_pos"].copy(),
        "dMeanW": d_mean,
        "cohend": d_mean / np.where(sd_pool > 0, sd_pool, np.nan),
        "dFracWpos": st["frac_pos"] - st["frac_neg"],
        "betaW": abs(beta) * st["meanW_pos"],
    }
    with np.errstate(invalid="ignore"):
        m, s = np.nanmean(d_mean), np.nanstd(d_mean, ddof=1)
    out["dMeanW_rowz"] = (d_mean - m) / s if s and np.isfinite(s) and s > 0 else np.full_like(d_mean, np.nan)
    return out


# ============================================================================
# collect all data for one scope (single model / merged)
# ============================================================================
def collect(pair_type, scope, metrics):
    """Run all gene pairs for one scope ('PL'/'P'/'DL'/'D' or 'merged').

    Returns dict:
      cols   : layer-pair column names
      rows   : gene-pair labels ('A-B')
      vals   : {metric: DataFrame[rows=gene pairs, cols=layer pairs]}
      ps     : DataFrame (same shape, MWU p)
      qs     : DataFrame (BH-FDR q, corrected over the whole matrix)
      sizes  : DataFrame (n_pos / n_neg per cell, taken from the first model; positive/negative samples are model-independent)
      n_sel  : DataFrame (in how many models each pair was selected; used for merged)
    """
    # ---- each model's context + selected pairs ----
    per_model = {}
    for ab, model in MODELS:
        x, z, u, v, labels, coords = P.load_ctx(model)
        uu, vv, _, _, n_pos, _, _ = P.build_samples(GROUP, N_NEG, z, u, v, labels, coords,
                                                    np.random.default_rng(SEED))
        key = layer_pair_key(uu, vv, labels)
        sel = pd.read_csv(f"{OUT}/{CFG}/{pair_type}/{model}/"
                          f"{SAMPLE_ID}_pair_ranking_effect_selected_{pair_type}.csv")
        res = pd.read_csv(f"{OUT}/{CFG}/{pair_type}/{model}/"
                          f"{SAMPLE_ID}_cellpair_ABBA_{pair_type}_results.csv")
        beta = {tuple(sorted((str(a).upper(), str(b).upper()))): float(c)
                for a, b, c in zip(res.gene_A, res.gene_B, res.coef)}   # sorted key, to avoid A/B order inconsistency
        per_model[ab] = dict(x=x, uu=uu, vv=vv, n_pos=n_pos, key=key, sel=sel, beta=beta)

    ref = next(iter(per_model.values()))
    codes, labs, n_diag = layer_pair_columns(ref["key"][:ref["n_pos"]])

    # ---- row set ----
    if scope == "merged":
        from collections import Counter
        cnt = Counter()
        for ab, _ in MODELS:
            for a, b in zip(per_model[ab]["sel"].gene_A, per_model[ab]["sel"].gene_B):
                cnt[(str(a), str(b))] += 1
        rows_src = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))   # first by how many models selected it, then by name
        row_keys = [k for k, _ in rows_src]
        n_sel = pd.Series([v for _, v in rows_src], index=[f"{a}-{b}" for a, b in row_keys])
        scopes = [ab for ab, _ in MODELS]           # the four-model grouping of columns
    else:
        sel = per_model[scope]["sel"]
        row_keys = [(str(a), str(b)) for a, b in zip(sel.gene_A, sel.gene_B)]
        n_sel = None
        scopes = [scope]

    s2i = P.sym2id_map()
    rows = [f"{a}-{b}" for a, b in row_keys]
    data = {ab: {m: [] for m in metrics} for ab in scopes}
    pdat = {ab: [] for ab in scopes}
    sizes = None
    for (ga, gb) in row_keys:
        ia, ib = s2i.get(ga.upper()), s2i.get(gb.upper())
        for ab in scopes:
            pm = per_model[ab]
            if ia is None or ib is None:
                st = None
            else:
                st = pair_layer_stats(pm["x"], ia, ib, pm["uu"][:pm["n_pos"]], pm["vv"][:pm["n_pos"]],
                                      pm["uu"][pm["n_pos"]:], pm["vv"][pm["n_pos"]:],
                                      pm["key"][:pm["n_pos"]], pm["key"][pm["n_pos"]:], codes)
            if st is None:
                for m in metrics:
                    data[ab][m].append(np.full(len(codes), np.nan))
                pdat[ab].append(np.full(len(codes), np.nan))
                continue
            if sizes is None:
                sizes = pd.DataFrame({"n_pos": st["n_pos"], "n_neg": st["n_neg"]}, index=labs).T
            mm = metrics_from_stats(st, pm["beta"].get(tuple(sorted((ga.upper(), gb.upper()))), np.nan))
            for m in metrics:
                data[ab][m].append(mm[m])
            pdat[ab].append(st["p"])

    out = {"cols": labs, "rows": rows, "n_diag": n_diag, "scopes": scopes, "sizes": sizes,
           "n_sel": n_sel, "vals": {}, "ps": {}, "qs": {}}
    for ab in scopes:
        for m in metrics:
            M = pd.DataFrame(np.vstack(data[ab][m]), index=rows, columns=labs)
            out["vals"][(ab, m)] = M
        Pm = pd.DataFrame(np.vstack(pdat[ab]), index=rows, columns=labs)
        out["ps"][ab] = Pm
        flat = Pm.values.ravel()
        ok = ~np.isnan(flat)
        q = np.full(flat.shape, np.nan)
        if ok.sum():
            q[ok] = multipletests(flat[ok], method="fdr_bh")[1]
        out["qs"][ab] = pd.DataFrame(q.reshape(Pm.shape), index=rows, columns=labs)
    return out


# ============================================================================
# plotting
# ============================================================================
def _stars(q):
    """Convert q values to stars."""
    if not np.isfinite(q):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def _heat_ax(ax, M, Q, cols, n_diag, metric, show_p, title, row_labels=None,
             group_width=None, fig=None, cbar_label=None):
    """Draw a heatmap on the given ax (values + optional stars); columns grouped by layer pair, with white lines between blocks."""
    V = M.values.astype(float)
    finite = V[np.isfinite(V)]
    if finite.size == 0:
        ax.axis("off"); return None
    # sequential colormap: meanW_pos / betaW (non-negative); diverging: the rest (around 0)
    if metric in ("meanW_pos", "betaW"):
        cmap, kwargs = "viridis", dict(vmin=float(np.nanpercentile(finite, 2)),
                                       vmax=float(np.nanpercentile(finite, 98)))
    else:
        hi = float(np.nanpercentile(np.abs(finite), 98)) or 1.0
        if metric == "dMeanW_rowz":
            hi = min(hi, 3.0)
        cmap, kwargs = "RdBu_r", dict(vmin=-hi, vmax=hi)
    im = ax.imshow(np.ma.masked_invalid(V), aspect="auto", cmap=cmap, interpolation="nearest", **kwargs)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=7)
    if row_labels is not None:
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=6.5)
    else:
        ax.set_yticks([])
    if show_p and Q is not None:
        for i in range(V.shape[0]):
            for j in range(V.shape[1]):
                s = _stars(Q.values[i, j])
                if s:
                    ax.text(j, i, s, ha="center", va="center", fontsize=6,
                            color="black", fontweight="bold")
    # block vertical line (within-layer | cross-layer) and thick separators between model groups
    ax.axvline(n_diag - 0.5, color="black", lw=1.4)
    if group_width:
        for g in range(1, V.shape[1] // group_width):
            ax.axvline(g * group_width - 0.5, color="white", lw=2.5)
    ax.set_title(title, fontsize=9)
    return im


def save_fig(fig, outpath):
    fig.savefig(outpath, bbox_inches="tight", dpi=200)
    fig.savefig(os.path.splitext(outpath)[0] + ".pdf", bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_single(data, ab, metric, show_p, outpath):
    """Single-model heatmap: rows = that model's selected pairs, columns = layer pairs."""
    M = data["vals"][(ab, metric)]; Q = data["qs"][ab]
    fig, ax = plt.subplots(figsize=(6.4, max(4, 0.16 * len(M) + 2)), dpi=200)
    im = _heat_ax(ax, M, Q, data["cols"], data["n_diag"], metric, show_p,
                  f"{ab} | {metric} | {'BH-FDR stars' if show_p else 'values'}"
                  f"  (rows: {ab} selected pairs, n={len(M)})", row_labels=list(M.index))
    fig.colorbar(im, ax=ax, shrink=0.6, label=metric)
    save_fig(fig, outpath)


def plot_heatmap_merged(data, metric, show_p, outpath):
    """Merged heatmap: rows = union of the 4 models' selected pairs, columns = 4 models × layer pairs (grouped)."""
    blocks, qblocks = [], []
    for ab in data["scopes"]:
        blocks.append(data["vals"][(ab, metric)]); qblocks.append(data["qs"][ab])
    M = pd.concat(blocks, axis=1)
    Q = pd.concat(qblocks, axis=1)
    labels = list(M.index)
    fig, ax = plt.subplots(figsize=(max(10, 0.34 * M.shape[1] + 3), max(4, 0.16 * len(M) + 2.5)),
                           dpi=200)
    im = _heat_ax(ax, M, Q, list(M.columns), data["n_diag"], metric, show_p,
                  f"merged | {metric} | {'BH-FDR stars' if show_p else 'values'}"
                  f"  (rows: union of 4 models' selected pairs, n={len(M)}; "
                  f"cols: {', '.join(data['scopes'])} × layer pairs)",
                  row_labels=labels, group_width=len(data["cols"]))
    # label the model groups at the top
    W = len(data["cols"])
    for gi, ab in enumerate(data["scopes"]):
        ax.text(gi * W + (W - 1) / 2, -1.2, ab, ha="center", va="bottom", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.6, label=metric)
    save_fig(fig, outpath)


def plot_waterfall_single(data, ab, metric, show_p, outpath):
    """Single-model waterfall: x = layer pairs, bars = mean metric over that model's selected pairs (SEM error bars), sorted by bar height descending."""
    M = data["vals"][(ab, metric)]; Q = data["qs"][ab]
    v = M.mean(axis=0, skipna=True).values
    sd = M.std(axis=0, skipna=True, ddof=1).values
    n = M.notna().sum(axis=0).values
    sem = sd / np.sqrt(np.maximum(n, 1))
    qv = Q.median(axis=0, skipna=True).values          # median q of the column (representing that layer pair overall)
    order = np.argsort(-np.nan_to_num(v, nan=-1e9))
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=200)
    xs = np.arange(len(v))
    colors = ["#D62728" if (np.isfinite(qv[i]) and qv[i] < 0.05) else "#BBBBBB" for i in order]
    ax.bar(xs, v[order], yerr=sem[order], color=colors, edgecolor="black", linewidth=0.5,
           error_kw=dict(lw=0.8, capsize=2))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels([data["cols"][i] for i in order], rotation=45,
                                          ha="right", fontsize=8)
    ax.axvline(data["n_diag"] - 0.5, color="black", ls=":", lw=1.2)
    if show_p:
        for k, i in enumerate(order):
            s = _stars(qv[i])
            if s:
                ax.text(k, v[i] + (sem[i] if np.isfinite(sem[i]) else 0), s, ha="center",
                        va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel(f"mean {metric} over {ab} selected pairs (±SEM)")
    ax.set_title(f"{ab} | {metric} | waterfall over layer pairs"
                 f"{'  (* BH-FDR<0.05)' if show_p else ''}   "
                 f"[red bars = column median q<0.05; n = {int(np.nanmax(n))} pairs]", fontsize=9)
    fig.tight_layout(); save_fig(fig, outpath)


def plot_waterfall_merged(data, metric, show_p, outpath):
    """Merged waterfall: x = layer pairs (ordered by the four-model mean descending), 4 model bars per layer pair."""
    cols = data["cols"]; scopes = data["scopes"]
    V = np.vstack([data["vals"][(ab, metric)].mean(axis=0, skipna=True).values for ab in scopes])
    Qm = np.vstack([data["qs"][ab].median(axis=0, skipna=True).values for ab in scopes])
    order = np.argsort(-np.nan_to_num(V.mean(axis=0), nan=-1e9))
    ngrp = len(scopes); w = 0.8 / ngrp
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    cs = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD"]
    for gi, ab in enumerate(scopes):
        xs = np.arange(len(order)) + (gi - (ngrp - 1) / 2) * w
        ax.bar(xs, V[gi][order], width=w * 0.92, color=cs[gi % len(cs)], label=ab,
               edgecolor="black", linewidth=0.4)
        if show_p:
            for k, i in enumerate(order):
                s = _stars(Qm[gi][i])
                if s:
                    ax.text(xs[k], V[gi][i], s, ha="center", va="bottom", fontsize=5.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([cols[i] for i in order], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"mean {metric} over each model's selected pairs")
    ax.set_title(f"merged (4 models) | {metric} | waterfall over layer pairs"
                 f"{'  (* BH-FDR<0.05)' if show_p else ''}", fontsize=9)
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout(); save_fig(fig, outpath)


# ============================================================================
# main flow
# ============================================================================
def main():
    ap = argparse.ArgumentParser(description="layer-profile heatmap/waterfall plots (6 metrics × 5 scopes × 2 types × with/without p)",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--sample", default="151676", choices=sorted(P.SCENARIOS),
                    help="dataset scenario (must match the module header; the module header has already switched the global config accordingly)")
    ap.add_argument("--pairs", default="PPI,LR", help="which types to plot (comma-separated)")
    ap.add_argument("--metrics", default=",".join(METRICS), help="which metrics to plot (comma-separated)")
    ap.add_argument("--scopes", default="PL,P,DL,D,merged", help="single models + merged")
    args = ap.parse_args()
    metrics = [m for m in args.metrics.split(",") if m in METRICS]
    scopes = args.scopes.split(",")

    for pair_type in [p for p in args.pairs.split(",") if p in ("PPI", "LR")]:
        print(f"\n=== {pair_type} ===")
        for scope in scopes:
            data = collect(pair_type, scope, metrics)
            if data["sizes"] is not None:
                d = f"{DST_ROOT}/{pair_type}/tables"
                os.makedirs(d, exist_ok=True)
                data["sizes"].to_csv(f"{d}/layerpair_sample_sizes_{scope if scope != 'merged' else 'ref'}.csv")
            blocks = data["scopes"] if scope == "merged" else [scope]
            for m in metrics:
                for show_p in (False, True):
                    suff = "_p" if show_p else ""
                    hd = f"{DST_ROOT}/{pair_type}/heatmap/{'merged' if scope == 'merged' else scope}"
                    wd = f"{DST_ROOT}/{pair_type}/waterfall/{'merged' if scope == 'merged' else scope}"
                    os.makedirs(hd, exist_ok=True); os.makedirs(wd, exist_ok=True)
                    if scope == "merged":
                        plot_heatmap_merged(data, m, show_p, f"{hd}/{m}{suff}.png")
                        plot_waterfall_merged(data, m, show_p, f"{wd}/{m}{suff}.png")
                    else:
                        plot_heatmap_single(data, scope, m, show_p, f"{hd}/{m}{suff}.png")
                        plot_waterfall_single(data, scope, m, show_p, f"{wd}/{m}{suff}.png")
                # value tables
                td = f"{DST_ROOT}/{pair_type}/tables"; os.makedirs(td, exist_ok=True)
                pref = "merged_" if scope == "merged" else ""   # name merged separately, to avoid overwriting single-model tables
                for ab in blocks:
                    data["vals"][(ab, m)].round(8).to_csv(f"{td}/{pref}{ab}_{m}_values.csv")
                    data["qs"][ab].to_csv(f"{td}/{pref}{ab}_{m}_qvalues.csv")
            print(f"  [{scope}] rows {len(data['rows'])}  cols {len(data['cols'])}  "
                  f"metrics {len(metrics)} -> figures {2 * 2 * len(metrics)}", flush=True)
    print(f"\noutput directory: {DST_ROOT}")


if __name__ == "__main__":
    main()
