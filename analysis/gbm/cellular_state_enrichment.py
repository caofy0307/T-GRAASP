#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Nature-style enrichment bubble plot (vertical layout)."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#222222",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
})

PREFER = ["GO_Biological_Process_2026", "GO_Biological_Process_2023",
          "KEGG_2026", "KEGG_2021_Human",
          "Reactome_Pathways_2024", "Reactome_2022",
          "MSigDB_Hallmark_2020",
          "GO_Molecular_Function_2026", "GO_Cellular_Component_2026"]


def lib_label(lib):
    if lib.startswith("GO_Biological_Process"):
        return "GO biological process"
    if lib.startswith("GO_Molecular_Function"):
        return "GO molecular function"
    if lib.startswith("GO_Cellular_Component"):
        return "GO cellular component"
    if lib.startswith("KEGG"):
        return "KEGG pathway"
    if lib.startswith("Reactome"):
        return "Reactome pathway"
    if "Hallmark" in lib:
        return "Hallmark gene set"
    return lib


def clean_term(t, lib):
    t = str(t)
    t = re.sub(r"\s*\(GO:\d+\)\s*$", "", t)          # strip the GO ID
    if lib.startswith("KEGG"):
        t = t.title()                                  # KEGG uppercase -> title case
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > 55:
        t = t[:54] + "…"
    return t


def parse_overlap(ov):
    a, b = str(ov).split("/")
    return int(a), int(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--topn", type=int, default=10)
    args = ap.parse_args()

    res = pd.read_csv(args.csv)
    qcol = "Adjusted P-value" if "Adjusted P-value" in res.columns else "q"
    ovcol = "Overlap" if "Overlap" in res.columns else "ov"

    libs = [l for l in PREFER if l in set(res.Gene_set)]
    libs += [l for l in sorted(set(res.Gene_set)) if l not in libs]
    if not libs:
        raise SystemExit("no usable Gene_set")

    # global color scale (shared colorbar)
    panels = []
    vmax = 0.0
    for lib in libs:
        sub = res[res.Gene_set == lib].sort_values(qcol).head(args.topn)
        if sub.empty:
            continue
        ratio = sub[ovcol].apply(lambda x: parse_overlap(x)[0] / max(parse_overlap(x)[1], 1))
        mlq = -np.log10(sub[qcol].astype(float).clip(lower=1e-300))
        vmax = max(vmax, mlq.max())
        panels.append((lib, sub, ratio, mlq))

    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(7.2, 2.55 * n), sharex=False)
    if n == 1:
        axes = [axes]
    norm = plt.Normalize(0, vmax)

    for i, (ax, (lib, sub, ratio, mlq)) in enumerate(zip(axes, panels)):
        counts = sub[ovcol].apply(lambda x: parse_overlap(x)[0])
        sc = ax.scatter(ratio, np.arange(len(sub)), s=counts * 26,
                        c=mlq, cmap="viridis", edgecolors="white",
                        linewidths=0.4, zorder=3, norm=norm)
        terms = [clean_term(t, lib) for t in sub["Term"]]
        ax.set_yticks(np.arange(len(sub)))
        ax.set_yticklabels(terms, fontsize=9)
        ax.set_xlabel("Gene ratio", fontsize=10)
        ax.set_xlim(0, ratio.max() * 1.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", length=3)
        ax.set_title(f"{'abcdefghij'[i]}  {lib_label(lib)}", fontsize=10.5,
                     loc="left", pad=6, color="#222222")

    # shared colorbar at the bottom
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"),
                        ax=axes, fraction=0.025, pad=0.02, aspect=30)
    cbar.set_label("−log₁₀(adjusted P)", fontsize=9)
    cbar.ax.tick_params(labelsize=8, length=2)
    cbar.outline.set_linewidth(0.5)

    fig.align_ylabels(axes)
    out = args.out or (str(Path(args.csv).with_suffix("")) + ".nature")
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=600, bbox_inches="tight")
    print(f"saved: {out}.png/pdf")


if __name__ == "__main__":
    main()
