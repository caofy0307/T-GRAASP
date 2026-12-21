#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Matrix GW: D1 (physical distance) vs D2 = 1/ap - 1, each normalized to [0,1]."""
import numpy as np, pandas as pd, re, os, sys, warnings, gc, time, random
warnings.filterwarnings("ignore")
import torch
from sklearn.metrics import pairwise_distances
from scipy.stats import mannwhitneyu
import ot

# ---- Patch knn_graph (same as the original script) ----
from sklearn.neighbors import NearestNeighbors
import torch_geometric.nn
import torch_geometric.nn.pool as _pyg_pool
def _knn_fallback(x, k, batch=None, loop=False, flow='source_to_target'):
    x_np = x.detach().cpu().numpy(); k = min(k, len(x_np)-1)
    if k < 1: k = 1
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto').fit(x_np)
    _, idx = nbrs.kneighbors(x_np)
    src, tgt = [], []
    for i in range(len(x_np)):
        for j in range(1, k+1): src.append(i); tgt.append(idx[i, j])
    return torch.tensor([src, tgt], dtype=torch.long, device=x.device)
torch_geometric.nn.knn_graph = _knn_fallback
torch_geometric.nn.pool.knn_graph = _knn_fallback
_pyg_pool.knn_graph = _knn_fallback

sys.path.insert(0, '/myproject/soft_final/T-GRAASP/T-GRAASP')
from tgraasp.models import STx_encoder, STx_discriminator, STx_ARGVA
from tgraasp.utils import load_ppi_connectivity

# ==================== Config ====================
RAW_DIR   = "/myproject/SGE2/raw/"
PPI_PATH  = "/myproject/ARVGA/PPI/PPI.connect1_400.txt"
OUT_DIR   = "/myproject/SGE2/ARVGA/panelB_forest_output/"
SEED      = 42
DEVICE    = "cpu"
EPS       = 1e-3

N_PTS     = int(sys.argv[1]) if len(sys.argv) > 1 else 500
RUN_START = int(sys.argv[2]) if len(sys.argv) > 2 else 11
RUN_END   = int(sys.argv[3]) if len(sys.argv) > 3 else 100

SAMPLES = [
    {"id": "151676",
     "real_dir": "/myproject/soft_final/Rebuttle/test_result/",
     "shuf_dir": "/myproject/soft_final/Rebuttle/shuffle_result/"},
]

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)


def load_refs(sample_id):
    tr = []
    with open(f'{RAW_DIR}/{sample_id}_truth.txt') as f:
        for line in f:
            m = re.findall(r'\"([^\"]*)\"', line)
            if len(m) >= 3 and m[0] != 'barcode':
                try: tr.append({'barcode': m[1], 'layer': int(m[2])})
                except: pass
    truth = pd.DataFrame(tr).set_index('barcode')
    pos = pd.read_csv(f'{RAW_DIR}/{sample_id}_position.txt', sep=r'\s+', header=0, index_col=0)
    common = truth.index.intersection(pos.index); truth = truth.loc[common]
    coord = pos.loc[common].iloc[:, [4, 5]].values.astype(float)
    y = np.array([f'L{int(l)}' for l in truth['layer'].values])
    nodes = pd.read_csv(f'{RAW_DIR}/{sample_id}_hvg_counts.txt', sep=r'\s+', header=0, index_col=0)
    x = torch.tensor(nodes.loc[:, common].values, dtype=torch.float).T   # (spots, genes)
    N = x.shape[1]
    con = load_ppi_connectivity(PPI_PATH, N)
    return dict(x=x, y=y, coord=coord, N=N, con=con)


def build_model(N, con):
    return STx_ARGVA(
        STx_encoder(in_channels=N, hidden_channels=96, out_channels=16, m=7, l=3, K=3,
                    connect=con, pi=0.75, n_heads=8),
        STx_discriminator(16, 8, 1), l=3)


def predict(m, refs):
    with torch.no_grad():
        z, _ = m.encode(None, refs["x"], None, None, None, None)
        ap = m.decoder.forward_all(z).cpu().numpy()
    return (ap + ap.T) / 2.0


def gw_norm(D1, ap):
    """Matrix GW: D1 (true coordinate distances) vs D2=1/ap-1, each normalized to [0,1]."""
    D2 = 1.0 / (ap + EPS) - 1.0
    np.fill_diagonal(D2, 0.0)
    D1 = D1 / (D1.max() + 1e-12)
    D2 = D2 / (D2.max() + 1e-12)
    n = D1.shape[0]
    p = np.ones(n) / n
    gw2 = ot.gromov.gromov_wasserstein2(D1, D2, p, p, loss_fun='square_loss')
    return float(np.sqrt(gw2))


# ==================== Compute GW (Real vs Shuffle, per-run paired difference) ====================
print(f"[1/2] computing Gromov-Wasserstein (run {RUN_START}-{RUN_END}, n_pts={N_PTS}) ...")
gw_rows = []
for smp in SAMPLES:
    sid = smp["id"]
    refs = load_refs(sid)
    D1_full = pairwise_distances(refs["coord"])
    n_spots = D1_full.shape[0]
    rng_sub = np.random.default_rng(SEED)
    idx = np.sort(rng_sub.choice(n_spots, size=min(N_PTS, n_spots), replace=False))
    D1 = D1_full[np.ix_(idx, idx)]

    model = build_model(refs["N"], refs["con"])
    real_gw, shuf_gw = [], []
    for run in range(RUN_START, RUN_END + 1):
        rp = f"{smp['real_dir']}/best_model_knn_noy_run{run}.pkl"
        sp = f"{smp['shuf_dir']}/best_model_knn_noy_run{run}_shuffle.pkl"
        if not os.path.exists(rp) or not os.path.exists(sp):
            continue
        try:
            model.load_state_dict(torch.load(rp, map_location=DEVICE), strict=True); model.eval()
            ap_r = predict(model, refs)
            model.load_state_dict(torch.load(sp, map_location=DEVICE), strict=True); model.eval()
            ap_s = predict(model, refs)
            real_gw.append(gw_norm(D1, ap_r[np.ix_(idx, idx)]))
            shuf_gw.append(gw_norm(D1, ap_s[np.ix_(idx, idx)]))
        except Exception as e:
            print(f"    {sid} run{run} skipped: {e}")
        if run % 10 == 0:
            print(f"    run{run} done (n={len(real_gw)})", flush=True)

    real_gw = np.array(real_gw); shuf_gw = np.array(shuf_gw)
    diff = real_gw - shuf_gw
    mean_d = diff.mean()
    se = diff.std() / np.sqrt(len(diff))
    gw_rows.append({'sample': sid, 'metric': 'gw',
                    'real_mean': real_gw.mean(), 'shuf_mean': shuf_gw.mean(),
                    'diff_mean': mean_d, 'diff_ci_low': mean_d - 1.96*se,
                    'diff_ci_high': mean_d + 1.96*se, 'n': len(diff)})
    p = mannwhitneyu(real_gw, shuf_gw, alternative="less")[1]
    print(f"  {sid}: gw real={real_gw.mean():.4f}±{real_gw.std():.4f}  "
          f"shuf={shuf_gw.mean():.4f}±{shuf_gw.std():.4f}  "
          f"diff={mean_d:+.4f}  MWU P={p:.3f}  (n={len(diff)})", flush=True)

# ==================== Merge original 3 metrics + GW, plot 4 panels ====================
print("[2/2] plotting the 4-panel forest plot ...")
df_old = pd.read_csv(f"{OUT_DIR}/forest_data.csv")
df_new = pd.concat([df_old, pd.DataFrame(gw_rows)], ignore_index=True)
df_new.to_csv(f"{OUT_DIR}/forest_data_with_gw.csv", index=False)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'figure.dpi': 200, 'savefig.dpi': 200,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})

METRIC_META = {
    'pearson': {'label': 'Correlation (Pearson)', 'better': 'higher', 'color': '#0072B2'},
    'kl':      {'label': 'KL Divergence', 'better': 'lower', 'color': '#D55E00'},
    'wass':    {'label': 'Wasserstein', 'better': 'lower', 'color': '#009E73'},
    'gw':      {'label': 'Gromov–Wasserstein (norm.)', 'better': 'lower', 'color': '#6A3D9A'},
}

fig, axes = plt.subplots(1, 4, figsize=(19, 4.5), sharey=True)
fig.suptitle('Cross-sample block matrix fit: Real - Shuffle difference (95% CI)', fontsize=12)

for ax, (metric, meta) in zip(axes, METRIC_META.items()):
    sub = df_new[df_new['metric'] == metric].sort_values('diff_mean')
    if len(sub) == 0:
        ax.set_title(meta['label']); continue
    samples = sub['sample'].values
    diffs = sub['diff_mean'].values
    lows = sub['diff_ci_low'].values
    highs = sub['diff_ci_high'].values
    y = np.arange(len(samples))
    for yi, (d, lo, hi) in enumerate(zip(diffs, lows, highs)):
        ax.plot([lo, hi], [yi, yi], color='black', linewidth=1.5, zorder=2)
        ax.plot([d], [yi], marker='o', markersize=7, color=meta['color'], zorder=3)
    ax.axvline(0, color='gray', linestyle='--', linewidth=1)
    for yi, (d, lo, hi) in enumerate(zip(diffs, lows, highs)):
        ax.text(hi + (hi-lo)*0.15, yi, f'{d:+.3f}', va='center', fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(samples, fontsize=9)
    ax.set_xlabel(f'{meta["label"]} diff\n(Real - Shuffle)', fontsize=9)
    ax.set_title(f'{meta["label"]}\n(better = {"higher" if meta["better"]=="higher" else "lower"})',
                 fontsize=9)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='x', linestyle='--', alpha=0.4)

fig.tight_layout(rect=[0, 0, 1, 0.92])
for ext in ("png", "pdf"):
    fig.savefig(f'{OUT_DIR}/panelB_forest_plot_with_gw.{ext}', dpi=200, bbox_inches='tight')
plt.close(fig)
print(f"  saved: {OUT_DIR}/panelB_forest_plot_with_gw.png/.pdf")
print(f"  data:   {OUT_DIR}/forest_data_with_gw.csv")
print("\n=== 4-metric summary ===")
print(df_new.round(4).to_string(index=False))
