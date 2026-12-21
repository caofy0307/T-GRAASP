#!/usr/bin/env python3
"""Visualise real vs permuted (shuffled-graph) results.

Plots the distribution of a metric across permuted runs as the null, and marks the real-model
value on top (vertical line + annotation). Uses ``paired_statistics`` for the paired Wilcoxon /
rank-biserial r summary.

Usage:
    python plot_real_permuted.py --real real.csv --permuted permuted.csv --metric AUROC
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paired_statistics import run as paired_stats


def main(args):
    real = pd.read_csv(args.real)
    permuted = pd.read_csv(args.permuted)

    real_vals = real[args.value_col].dropna().to_numpy(float)
    perm_vals = permuted[args.value_col].dropna().to_numpy(float)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.hist(perm_vals, bins=30, color="#B8B8B8", alpha=0.7, density=True, label="Permuted (null)")
    real_val = real_vals[0] if real_vals.size == 1 else np.median(real_vals)
    ax.axvline(real_val, color="#C14B3A", lw=2, label=f"Real ({real_val:.3f})")

    if args.paired:
        stat = paired_stats(real, permuted, paired=True, value_col=args.value_col)
        ax.set_title(f"{args.metric}: real vs permuted\n"
                     f"Wilcoxon P = {stat['p']:.2e}, rank-biserial r = {stat['rank_biserial_r']:+.3f}",
                     fontsize=10)
    else:
        stat = paired_stats(real, permuted, paired=False, value_col=args.value_col)
        ax.set_title(f"{args.metric}: real vs permuted\n"
                     f"Mann–Whitney P = {stat['p']:.2e}, rank-biserial r = {stat['rank_biserial_r']:+.3f}",
                     fontsize=10)

    ax.set_xlabel(args.metric)
    ax.set_ylabel("density")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = args.out or f"real_vs_permuted_{args.metric}.png"
    fig.savefig(out, dpi=300)
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True)
    parser.add_argument("--permuted", required=True)
    parser.add_argument("--value_col", default="value")
    parser.add_argument("--metric", default="AUROC")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    main(args)
