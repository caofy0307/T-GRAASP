#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Edge-score boxplots with run-level statistics."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family": "sans-serif",
                            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                            "font.size": 11, "axes.linewidth": 1.0,
                            "pdf.fonttype": 42, "ps.fonttype": 42})
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, rankdata

CSV = "/myproject/SGE2/ARVGA/edge_score_output/edge_score_stats_100runs.csv"
OUT = "/myproject/SGE2/ARVGA/edge_score_output/"
SEED = 42

# three group colors (reuse the existing figure style: green=true edges / gray=non-edges / orange=shuffle)
C_EDGE = "#009E73"      # true edges
C_NONEDGE = "#999999"   # non-edges
C_SHUFFLE = "#D55E00"   # shuffle true edges


def rank_biserial(a, b):
    """Matched-pairs rank-biserial correlation (paired with the Wilcoxon signed-rank test).

    r = (W+ - W-) / (W+ + W-), where W+/W- are the positive/negative rank sums of the non-zero differences.
    Range [-1, 1]: +1 all a>b, -1 all a<b, 0 no direction.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    nz = d[d != 0]
    if len(nz) == 0:
        return np.nan
    r = rankdata(np.abs(nz))
    Wp = r[nz > 0].sum()
    Wn = r[nz < 0].sum()
    return (Wp - Wn) / (Wp + Wn)


def paired_test(a, b, alternative="greater"):
    """Paired within the same run: a vs b. Returns p, n, fraction of runs with consistent direction, paired median difference, rank-biserial r."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    d = a - b
    if n < 2:
        return dict(p=np.nan, n=n, frac=np.nan, med_diff=np.nan, rb=np.nan)
    # method='exact': with n=100 all-same-direction, the normal approximation hits the floating-point floor, so use the exact distribution for the true p
    p = wilcoxon(a, b, alternative=alternative, method="exact").pvalue
    # scipy's one-sided exact test can underflow to 0 under extreme agreement; then use the sign-test exact bound 2^-n
    if p == 0.0 or (np.isfinite(p) and p < 2.0 ** (-n)):
        p = 2.0 ** (-n) if alternative != "two-sided" else 2.0 ** (-(n - 1))
    if alternative == "greater":
        nwin = int((d > 0).sum())
    elif alternative == "less":
        nwin = int((d < 0).sum())
    else:
        nwin = int((d != 0).sum())
    return dict(p=p, n=n, frac=nwin / n, med_diff=float(np.median(d)),
                rb=rank_biserial(a, b))


def pstr(p):
    if np.isnan(p):
        return "P=nan"
    if p < 0.001:
        return f"P={p:.1e}"
    return f"P={p:.3f}"


def draw_boxpoints(ax, data, colors, labels, title, ylabel, note=None):
    """box + jitter points, no connecting lines."""
    rng = np.random.default_rng(SEED)
    positions = np.arange(1, len(data) + 1)
    bp = ax.boxplot(data, positions=positions, widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.4),
                    boxprops=dict(linewidth=1.1),
                    whiskerprops=dict(linewidth=1.0),
                    capprops=dict(linewidth=1.0),
                    flierprops=dict(marker="o", markersize=3, markerfacecolor="black",
                                    markeredgecolor="none", alpha=0.4),
                    showfliers=False)   # outliers are shown by the jitter points below
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for pos, vals in zip(positions, data):
        jit = (rng.random(len(vals)) - 0.5) * 0.28
        ax.scatter(pos + jit, vals, s=12, c="black", alpha=0.45, linewidths=0, zorder=3)

    # leave headroom at the top of the y axis for the annotation
    allv = np.concatenate([np.asarray(v, dtype=float) for v in data])
    lo, hi = np.nanmin(allv), np.nanmax(allv)
    span = hi - lo if hi > lo else 1.0
    ax.set_ylim(lo - span * 0.10, hi + span * 0.30)

    # annotation (p + effect size δ) placed in the top headroom; note that the unit of the test is run
    if note:
        ax.text(0.5, 1.0, note, transform=ax.transAxes, ha="center", va="top",
                fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0.5, len(data) + 0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def note_text(n_runs, pairs, short):
    """Compose the annotation: short = {group short names}. r = matched-pairs rank-biserial correlation."""
    lines = [f"Wilcoxon signed-rank (n={n_runs} runs)"]
    for i, j, t in pairs:
        lines.append(f"{short[i]} vs {short[j]}: {pstr(t['p'])}, r={t['rb']:+.2f}")
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(CSV)
    print(f"loaded {CSV}: {df.shape[0]} runs, {df.shape[1]} columns")

    R_edge = df["real_edge_score"].values
    R_none = df["real_nonedges_score"].values
    S_edge = df["shuf_edge_score"].values
    R_auc = df["real_auc"].values
    S_auc = df["shuf_auc"].values

    # ---- statistics ----
    t_edge_vs_none = paired_test(R_edge, R_none, "greater")       # true edges > non-edges
    t_real_vs_shuf = paired_test(R_edge, S_edge, "greater")       # Real true edges > Shuffle true edges
    t_none_vs_shuf = paired_test(R_none, S_edge, "two-sided")     # reference
    t_auc = paired_test(R_auc, S_auc, "greater")                  # Real AUC > Shuffle AUC

    rows = [
        dict(comparison="True edges vs Non-edges (Real)", alt="greater", **t_edge_vs_none),
        dict(comparison="True edges Real vs True edges Shuffle", alt="greater", **t_real_vs_shuf),
        dict(comparison="Non-edges Real vs True edges Shuffle", alt="two-sided", **t_none_vs_shuf),
        dict(comparison="AUC Real vs Shuffle", alt="greater", **t_auc),
    ]
    stats = pd.DataFrame(rows)
    stats.to_csv(f"{OUT}/edge_boxplot_stats.csv", index=False)

    print("\n=== per-comparison statistics (test unit = run, n=%d; r = matched-pairs rank-biserial) ===" % len(df))
    for r in rows:
        print(f"  {r['comparison']:<28s} {pstr(r['p']):>10s}  "
              f"n={r['n']:<3d} consistent fraction={r['frac']:.2f}  paired median diff={r['med_diff']:+.4f}  "
              f"r={r['rb']:+.3f}")

    n_runs = t_edge_vs_none["n"]

    # ---- Figure 1: two groups (true edges vs non-edges, Real) ----
    fig, ax = plt.subplots(figsize=(3.6, 4.2))
    draw_boxpoints(ax, [R_edge, R_none], [C_EDGE, C_NONEDGE],
                   ["True edges", "Non-edges"],
                   "Real model: edge vs non-edge",
                   "Predicted interaction score (per-run mean)",
                   note=note_text(n_runs, [(0, 1, t_edge_vs_none)],
                                  ["True edges", "Non-edges"]))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig_edge_2group.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: three groups (true edges / non-edges / Shuffle true edges) ----
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    draw_boxpoints(ax, [R_edge, R_none, S_edge], [C_EDGE, C_NONEDGE, C_SHUFFLE],
                   ["True edges\n(Real)", "Non-edges\n(Real)", "True edges\n(Shuffle)"],
                   "Edge score: Real vs Shuffle (3 groups)",
                   "Predicted interaction score (per-run mean)",
                   note=note_text(n_runs, [(0, 1, t_edge_vs_none), (0, 2, t_real_vs_shuf)],
                                  ["edges(Real)", "nonedges(Real)", "edges(Shuf)"]))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig_edge_3group.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: AUROC ----
    fig, ax = plt.subplots(figsize=(3.4, 4.2))
    draw_boxpoints(ax, [R_auc, S_auc], ["#0072B2", "#999999"],
                   ["Real", "Shuffle"],
                   "Link prediction AUROC",
                   "AUROC (per run)",
                   note=note_text(n_runs, [(0, 1, t_auc)], ["Real", "Shuffle"]))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig_auroc_boxpoints.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\nsaved:")
    for f in ("fig_edge_2group", "fig_edge_3group", "fig_auroc_boxpoints"):
        print(f"  {OUT}/{f}.png / .pdf")
    print(f"  {OUT}/edge_boxplot_stats.csv")


if __name__ == "__main__":
    main()
