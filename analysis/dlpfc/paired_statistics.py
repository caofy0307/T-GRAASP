#!/usr/bin/env python3
"""Paired / two-sample statistics: Wilcoxon + rank-biserial r (+ Cliff's δ).

Generic helpers used to compare a "real" set of per-run metrics against a "permuted/shuffled"
set (paired across runs), or two independent groups. Effect sizes:

  * rank-biserial correlation r = 1 - 2*U/(n1*n2)        (Mann–Whitney U, unpaired)
                               = 1 - 4*W/(n*(n+1))       (Wilcoxon signed-rank, paired)
  * Cliff's δ                = (#(x>y) - #(x<y)) / (n1*n2)

Usage:
    python paired_statistics.py --real real.csv --permuted permuted.csv --paired
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats


def mann_whitney(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    r = 1.0 - 2.0 * u / (len(x) * len(y))          # rank-biserial r (unpaired)
    return u, p, r


def wilcoxon_signed_rank(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    w, p = stats.wilcoxon(x, y)
    n = len(x)
    r = 1.0 - 4.0 * w / (n * (n + 1))              # rank-biserial r (paired)
    return w, p, r


def cliffs_delta(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))


def run(real, permuted, paired=True, value_col="value"):
    real = real[value_col].dropna().to_numpy(float)
    permuted = permuted[value_col].dropna().to_numpy(float)

    if paired:
        n = min(len(real), len(permuted))
        real, permuted = real[:n], permuted[:n]
        w, p, r = wilcoxon_signed_rank(real, permuted)
        return {"test": "Wilcoxon signed-rank", "n": n, "statistic": w, "p": p, "rank_biserial_r": r,
                "cliffs_delta": cliffs_delta(real, permuted),
                "real_median": np.median(real), "permuted_median": np.median(permuted)}
    u, p, r = mann_whitney(real, permuted)
    return {"test": "Mann–Whitney U", "n_real": len(real), "n_permuted": len(permuted),
            "statistic": u, "p": p, "rank_biserial_r": r, "cliffs_delta": cliffs_delta(real, permuted),
            "real_median": np.median(real), "permuted_median": np.median(permuted)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True, help="CSV with the real metrics")
    parser.add_argument("--permuted", required=True, help="CSV with the permuted/shuffled metrics")
    parser.add_argument("--value_col", default="value")
    parser.add_argument("--paired", action="store_true", help="paired (same runs) comparison")
    parser.add_argument("--out", default=None, help="optional output CSV")
    args = parser.parse_args()

    real = pd.read_csv(args.real)
    permuted = pd.read_csv(args.permuted)
    res = run(real, permuted, paired=args.paired, value_col=args.value_col)

    for k, v in res.items():
        print(f"{k}: {v}")
    if args.out:
        pd.DataFrame([res]).to_csv(args.out, index=False)
