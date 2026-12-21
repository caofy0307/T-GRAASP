#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TCGA forest plot for the final 12 gene pairs (9 PPI + 3 LR), width reduced by 10%."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 10,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

D = "/myproject/soft_final/Rebuttle/tmp/tmp_out/gbm_v3_p1/explain/P1/v2_P1_donly_corr/G0G1_interface_duel_N250/PPI/D"
TCGA = "/myproject/soft_final/tgraasp_kit/runs_v3_pc2/tcga"
OUT = "/myproject/soft_final/tgraasp_kit/runs_v3_pc2/explain/P1/前额叶_v2_P1/final_pairs_v2"

PAIRS = [
    ("IGFBP5", "SPP1", "ppi"),
    ("HSPA5", "HSPB1", "ppi"),
    ("ANXA1", "ENO1", "ppi"),
    ("SPP1", "VEGFA", "ppi"),
    ("HSPA5", "PGK1", "ppi"),
    ("CD44", "TGFBI", "ppi"),
    ("FN1", "ENO1", "ppi"),
    ("SLC2A3", "ENO1", "ppi"),
    ("A2M", "HSPA5", "ppi"),
    ("CD44", "SPP1", "lr"),
    ("CD44", "FN1", "lr"),
    ("VEGFA", "CD44", "lr"),
]


def main():
    e = pd.read_csv(f"{D}/lr_tcga_expr_combined.csv", index_col=0)
    cl = json.load(open(f"{TCGA}/clinical.json"))
    mo, st = {}, {}
    for r in cl:
        a = r.get("clinicalAttributeId")
        if a == "OS_MONTHS":
            mo[r["patientId"]] = float(r["value"])
        elif a == "OS_STATUS":
            st[r["patientId"]] = 1 if str(r["value"]).startswith("1:") else 0
    osdf = pd.DataFrame({"OS_MONTHS": mo, "OS_EVENT": st})

    rows = []
    for ga, gb, typ in PAIRS:
        sub = e[[ga, gb]].join(osdf, how="inner").dropna()
        z = sub[[ga, gb]].sub(sub[[ga, gb]].mean(0)).div(sub[[ga, gb]].std(0))
        sc = z.mean(1)
        d = pd.DataFrame({"s": sc, "T": sub.OS_MONTHS, "E": sub.OS_EVENT})
        c = CoxPHFitter(); c.fit(d, duration_col="T", event_col="E")
        hr = float(np.exp(c.params_["s"]))
        ci = np.exp(c.confidence_intervals_.loc["s"].values)
        p = float(c.summary.loc["s", "p"])
        rows.append((f"{ga}–{gb}", typ, hr, ci[0], ci[1], p))

    rows.sort(key=lambda x: -x[2])   # HR descending
    n = len(rows)
    fig, ax = plt.subplots(figsize=(5.76, 0.30 * n + 0.9))   # width 6.4 → 5.76 (−10%)
    y = np.arange(n)[::-1]

    xhr = [np.log2(r[2]) for r in rows]
    xlo = [np.log2(r[3]) for r in rows]
    xhi = [np.log2(r[4]) for r in rows]
    col = ["#E15759" if r[1] == "ppi" else "#4E79A7" for r in rows]

    for yy, x, lo, hi, c in zip(y, xhr, xlo, xhi, col):
        ax.plot([lo, hi], [yy, yy], color=c, lw=2.2, zorder=2)
        ax.plot([x, x], [yy - 0.18, yy + 0.18], color="white", lw=2.2, zorder=2.5)
        ax.plot(x, yy, marker="D", ms=7, color=c, mec="white", mew=0.8, zorder=3)
    ax.axvline(0, color="0.45", lw=0.9, ls=(0, (4, 2)), zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=13)
    ax.tick_params(axis="y", length=0)

    for yy, r in zip(y, rows):
        lab = f"{r[2]:.2f}  [{r[3]:.2f}–{r[4]:.2f}]"
        ax.text(1.02, yy, lab, transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=12)
        p = "P < 0.001" if r[5] < 0.001 else f"P = {r[5]:.3f}"
        ax.text(1.72, yy, p, transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=11.5, color="0.35")

    ticks = [np.log2(1.0), np.log2(1.25), np.log2(1.5), np.log2(1.75)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["1.0", "1.25", "1.5", "1.75"], fontsize=12)
    ax.set_xlabel("Hazard ratio (95% CI)", fontsize=13)
    ax.set_xlim(-0.08, 0.82)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", length=3, labelsize=12)

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="D", color="none", markerfacecolor="#E15759",
                      markeredgecolor="white", markersize=7, label="PPI pairs"),
               Line2D([0], [0], marker="D", color="none", markerfacecolor="#4E79A7",
                      markeredgecolor="white", markersize=7, label="LR pairs")]
    fig.legend(handles=handles, loc="lower right", fontsize=11, frameon=False,
               handletextpad=0.4, borderaxespad=0.4)

    fig.subplots_adjust(left=0.24, right=0.64, top=0.96, bottom=0.13)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/forest_11pairs_w90.{ext}", dpi=600, bbox_inches="tight")
    print(f"saved {OUT}/forest_11pairs_w90.png/pdf  ({n} pairs)")


if __name__ == "__main__":
    main()
