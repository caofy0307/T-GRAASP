#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exact Gromov-Wasserstein distance; normalize=True rescales both matrices by their max."""
import numpy as np, pandas as pd, re, os, sys, warnings, gc, time, random
warnings.filterwarnings("ignore")
import torch
from sklearn.metrics import pairwise_distances
from scipy.stats import mannwhitneyu
import ot

# ---- Patch knn_graph (same as two_panel.py / integrated_layer_eval.py) ----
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
REAL_DIR  = "/myproject/soft_final/Rebuttle/test_result/"
SHUF_DIR  = "/myproject/soft_final/Rebuttle/shuffle_result/"
OUT_DIR   = "/myproject/soft_final/Rebuttle/tmp/tmp_out/gw_wasserstein/"
SAMPLE    = "151676"
SEED      = 42
DEVICE    = "cpu"          # this machine has no GPU; on a GPU machine change to "cuda:0"
EPS       = 1e-3           # 1/ap to prevent division by zero

N_PTS     = int(sys.argv[1]) if len(sys.argv) > 1 else 500
RUN_START = int(sys.argv[2]) if len(sys.argv) > 2 else 11
RUN_END   = int(sys.argv[3]) if len(sys.argv) > 3 else 20
os.makedirs(OUT_DIR, exist_ok=True)

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)


def load_sample(sample_id):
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
    N = x.shape[1]                                                       # genes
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


def gw_between(D1, D2, normalize=False):
    """The exact GW distance given by the advisor. With normalize=True, each matrix is divided by its max to remove scale differences
    (GW is not invariant to the scale of a square matrix; the raw coordinate distance and 1/ap-1 differ by ~1000x, which would drown the signal)."""
    if normalize:
        D1 = D1 / (D1.max() + 1e-12)
        D2 = D2 / (D2.max() + 1e-12)
    n = D1.shape[0]
    p = np.ones(n) / n
    q = np.ones(n) / n
    gw2 = ot.gromov.gromov_wasserstein2(D1, D2, p, q, loss_fun='square_loss')
    return float(np.sqrt(gw2))


def main():
    refs = load_sample(SAMPLE)
    coord = refs["coord"]
    n_spots = coord.shape[0]
    print(f"sample={SAMPLE}  spots={n_spots}  genes={refs['N']}", flush=True)

    # true geometry: pairwise coordinate distances
    D1_full = pairwise_distances(coord)

    # fixed downsampling indices (real/shuffle use the same batch of spots)
    rng_sub = np.random.default_rng(SEED)
    if N_PTS < n_spots:
        idx = np.sort(rng_sub.choice(n_spots, size=N_PTS, replace=False))
    else:
        idx = np.arange(n_spots)
    D1 = D1_full[np.ix_(idx, idx)]
    print(f"downsample {n_spots} -> {len(idx)} spots (D1 {D1.shape})", flush=True)

    model = build_model(refs["N"], refs["con"])
    rows = []
    for lab, d, pat in [("real", REAL_DIR, "best_model_knn_noy_run{run}.pkl"),
                        ("shuffle", SHUF_DIR, "best_model_knn_noy_run{run}_shuffle.pkl")]:
        for run in range(RUN_START, RUN_END + 1):
            path = os.path.join(d, pat.format(run=run))
            if not os.path.exists(path):
                continue
            t = time.time()
            model.load_state_dict(torch.load(path, map_location=DEVICE), strict=True)
            model.eval()
            ap = predict(model, refs)
            D2_full = 1.0 / (ap + EPS) - 1.0
            np.fill_diagonal(D2_full, 0.0)
            D2 = D2_full[np.ix_(idx, idx)]
            gw = gw_between(D1, D2, normalize=False)
            gw_norm = gw_between(D1, D2, normalize=True)
            rows.append(dict(run=run, label=lab, gw=gw, gw_norm=gw_norm, n_pts=len(idx),
                             sec=round(time.time() - t, 2)))
            print(f"  {lab} run{run}: gw={gw:.4f}  gw_norm={gw_norm:.4f}  ({time.time()-t:.1f}s)",
                  flush=True)
        del model  # noqa
        gc.collect()
        model = build_model(refs["N"], refs["con"])

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/gw_per_run.csv", index=False)
    print("\n=== Gromov-Wasserstein (true coordinates vs predicted graph distance) ===")
    for key in ["gw", "gw_norm"]:
        g = df.groupby("label")[key]
        rv, sv = g.get_group("real").values, g.get_group("shuffle").values
        p = mannwhitneyu(rv, sv, alternative="less")[1]
        tag = "normalized" if key == "gw_norm" else "raw"
        print(f"[{tag}] real : {rv.mean():.4f} ± {rv.std():.4f}  (n={len(rv)})")
        print(f"[{tag}] shuf : {sv.mean():.4f} ± {sv.std():.4f}  (n={len(sv)})")
        print(f"[{tag}] MWU(real<shuffle) P = {p:.3e}")
    df.groupby("label")[["gw", "gw_norm"]].describe().round(4).to_csv(f"{OUT_DIR}/gw_summary.csv")
    # the main figure uses the normalized version (comparable scale); the raw version is in the CSV
    g = df.groupby("label")["gw_norm"]
    rv, sv = g.get_group("real").values, g.get_group("shuffle").values
    p = mannwhitneyu(rv, sv, alternative="less")[1]

    # boxplot
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.6, 4.2))
    bp = ax.boxplot([rv, sv], tick_labels=["Real", "Shuffle"], patch_artist=True, widths=0.5,
                    medianprops=dict(color="black", linewidth=1.2),
                    flierprops=dict(marker="o", markersize=3))
    for patch, c in zip(bp["boxes"], ["#0072B2", "#999999"]):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.text(0.5, 0.95, f"MWU P={p:.1e}", transform=ax.transAxes, ha="center", va="top",
            fontsize=8, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    ax.set_ylabel("Gromov–Wasserstein distance (normalized)")
    ax.set_title(f"{SAMPLE}  (n_pts={len(idx)}, {RUN_START}–{RUN_END})", fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT_DIR}/gw_real_vs_shuffle.{ext}", dpi=200, bbox_inches="tight")
    print(f"\nsaved: {OUT_DIR}/gw_per_run.csv, gw_summary.csv, gw_real_vs_shuffle.png/.pdf")


if __name__ == "__main__":
    main()
