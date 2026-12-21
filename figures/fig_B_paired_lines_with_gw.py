#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Matrix GW (z embedding): D2 = pairwise Euclidean distance of the 16-dim latent z."""
import numpy as np, pandas as pd, re, os, sys, warnings, gc, time, random
warnings.filterwarnings("ignore")
import torch
from sklearn.metrics import pairwise_distances
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wasserstein_distance, wilcoxon
from scipy.spatial.distance import jensenshannon
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import ot

# ---- Patch knn_graph (same as two_panel.py) ----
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
OUT_DIR   = "/myproject/SGE2/ARVGA/two_panel_output/"
CACHE_DIR = f"{OUT_DIR}/gw_cache/"
SEED      = 42
DEVICE    = "cpu"
EPS       = 1e-3
N_PTS     = int(sys.argv[1]) if len(sys.argv) > 1 else 500
K         = int(sys.argv[2]) if len(sys.argv) > 2 else 10
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

OTHER_SAMPLES = ["151507", "151508", "151509", "151673", "151674", "151675", "151676"]
OTHER_RUNS = range(11, 21)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


# ==================== Functions identical to two_panel.py ====================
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
    x = torch.tensor(nodes.loc[:, common].values, dtype=torch.float).T
    N = x.shape[1]
    dst = pairwise_distances(coord)
    cut = torch.sort(torch.tensor(dst[:, 100]))[0][6].item() + 5
    adj_true = (dst < cut).astype(float)
    triu = np.triu(adj_true, k=1); pos_edges = np.argwhere(triu > 0)
    rng = np.random.default_rng(SEED); neg_edges = set()
    while len(neg_edges) < len(pos_edges):
        i, j = rng.integers(0, len(coord), 2)
        if i == j: continue
        if i > j: i, j = j, i
        if adj_true[i, j] == 0: neg_edges.add((int(i), int(j)))
    neg_edges = np.array(list(neg_edges))
    con = load_ppi_connectivity(PPI_PATH, N)
    return dict(x=x, y=y, coord=coord, adj_true=adj_true, N=N, con=con,
                pos_edges=pos_edges, neg_edges=neg_edges,
                link_y=np.concatenate([np.ones(len(pos_edges)), np.zeros(len(neg_edges))]))


def build_model(N, con):
    return STx_ARGVA(
        STx_encoder(in_channels=N, hidden_channels=96, out_channels=16, m=7, l=3, K=3,
                    connect=con, pi=0.75, n_heads=8),
        STx_discriminator(16, 8, 1), l=3)


def predict(m, refs):
    with torch.no_grad():
        z, _ = m.encode(None, refs["x"], None, None, None, None)
        ap = m.decoder.forward_all(z).cpu().numpy()
        z_np = z.cpu().numpy()
    return (ap + ap.T) / 2.0, z_np


def zscore_block_np(W, labels):
    W = np.asarray(W, float); labels = np.asarray(labels)
    Wm = (W + W.T) / 2; np.fill_diagonal(Wm, 0)
    P_df = pd.get_dummies(labels); P = P_df.values.astype(float)
    obs = P.T @ Wm @ P; k = obs.sum(axis=1); total = k.sum()
    exp = np.outer(k, k) / (total + 1e-12)
    return pd.DataFrame((obs - exp) / (np.sqrt(exp) + 1e-12),
                        index=P_df.columns, columns=P_df.columns)


def to_prob(v):
    v = np.asarray(v, dtype=float)
    v = v - v.min() + 1e-12
    return v / v.sum()


def kl_div(p, q, eps=1e-12):
    p = np.asarray(p, float) + eps; q = np.asarray(q, float) + eps
    p = p / p.sum(); q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def block_metrics(true_adj, pred_adj, labels, B_true=None):
    PHYSICAL = ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L0']
    if B_true is None:
        B_true = zscore_block_np(true_adj, labels)
    B_pred = zscore_block_np(pred_adj, labels)
    present = [n for n in PHYSICAL if n in B_true.index]
    B_true = B_true.loc[present, present]
    B_pred = B_pred.reindex(index=present, columns=present)
    C = len(B_true)
    triu = np.triu_indices(C, k=1)
    vt, vp = B_true.values[triu], B_pred.values[triu]
    ok = ~(np.isnan(vt) | np.isnan(vp))
    vt, vp = vt[ok], vp[ok]
    out = {}
    out['corr'] = spearmanr(vt, vp)[0] if ok.sum() >= 3 else np.nan
    pt, pp = to_prob(vt), to_prob(vp)
    out['kl'] = kl_div(pt, pp)
    out['wasserstein'] = float(wasserstein_distance(pt, pp))
    return out


def adj_kl_div(ap, pos_edges):
    E = len(pos_edges)
    ap_sum = np.triu(ap, k=1).sum()
    pn = ap[pos_edges[:, 0], pos_edges[:, 1]] / ap_sum
    return float(-np.log(E) - np.mean(np.log(pn + 1e-300)))


def adj_wasserstein_edge_length(ap, pos_edges, coord, rng, n_sample=5000):
    true_lens = np.linalg.norm(coord[pos_edges[:, 0]] - coord[pos_edges[:, 1]], axis=1)
    tri_i, tri_j = np.triu_indices_from(ap, k=1)
    w = ap[tri_i, tri_j]; w = w / w.sum()
    sel = rng.choice(len(w), size=min(n_sample, len(w)), replace=False, p=w)
    pred_lens = np.linalg.norm(coord[tri_i[sel]] - coord[tri_j[sel]], axis=1)
    return float(wasserstein_distance(true_lens, pred_lens))


def gw_z(D1_sub, z_sub):
    """Matrix GW (z-embedding version): D2 = pairwise Euclidean distance of the latent z (16-dim)."""
    D2 = pairwise_distances(z_sub)
    D1 = D1_sub / (D1_sub.max() + 1e-12)
    D2 = D2 / (D2.max() + 1e-12)
    n = D1.shape[0]
    p = np.ones(n) / n
    gw2 = ot.gromov.gromov_wasserstein2(D1, D2, p, p, loss_fun='square_loss')
    return float(np.sqrt(gw2))


# ==================== Collect 7 samples × 10 runs ====================
print(f"[1/2] collecting 4 metrics across samples (corr / kl_adj / wasserstein / gw-z, N_PTS={N_PTS})...")
METRICS = ['corr', 'kl_adj', 'wasserstein', 'gw']
samples_data = {}
for sid in OTHER_SAMPLES:
    try:
        refs = load_sample(sid)
    except Exception as e:
        print(f"  [skip] {sid}: {e}")
        continue
    D1_full = pairwise_distances(refs["coord"])
    rng_sub = np.random.default_rng(SEED)
    idx = np.sort(rng_sub.choice(len(refs["coord"]), size=min(N_PTS, len(refs["coord"])),
                                 replace=False))
    D1_sub = D1_full[np.ix_(idx, idx)]
    np.save(f"{CACHE_DIR}/idx_{sid}.npy", idx)
    np.save(f"{CACHE_DIR}/D1_sub_{sid}.npy", D1_sub)

    s_real = {k: [] for k in METRICS}
    s_shuf = {k: [] for k in METRICS}
    B_true_cache = zscore_block_np(refs["adj_true"], refs["y"])
    m = build_model(refs["N"], refs["con"])
    for run in OTHER_RUNS:
        rp = f'{REAL_DIR}/best_model_knn_noy_{sid}_run{run}.pkl'
        sp = f'{SHUF_DIR}/best_model_knn_noy_{sid}_run{run}_shuffle.pkl'
        if not os.path.exists(rp) or not os.path.exists(sp):
            continue
        try:
            m.load_state_dict(torch.load(rp, map_location=DEVICE), strict=True); m.eval()
            ar, zr = predict(m, refs)
            m.load_state_dict(torch.load(sp, map_location=DEVICE), strict=True); m.eval()
            as_, zs = predict(m, refs)
            mr = block_metrics(refs["adj_true"], ar, refs["y"], B_true=B_true_cache)
            ms = block_metrics(refs["adj_true"], as_, refs["y"], B_true=B_true_cache)
            rng_w = np.random.default_rng(SEED + run)
            mr['kl_adj'] = adj_kl_div(ar, refs["pos_edges"])
            ms['kl_adj'] = adj_kl_div(as_, refs["pos_edges"])
            mr['wasserstein'] = adj_wasserstein_edge_length(ar, refs["pos_edges"], refs["coord"], rng_w)
            ms['wasserstein'] = adj_wasserstein_edge_length(as_, refs["pos_edges"], refs["coord"], rng_w)
            # downsample ap / z cache + GW (z-embedding)
            ap_r_sub = ar[np.ix_(idx, idx)]; ap_s_sub = as_[np.ix_(idx, idx)]
            zr_sub = zr[idx]; zs_sub = zs[idx]
            np.save(f"{CACHE_DIR}/ap_real_{sid}_{run}.npy", ap_r_sub)
            np.save(f"{CACHE_DIR}/ap_shuf_{sid}_{run}.npy", ap_s_sub)
            np.save(f"{CACHE_DIR}/z_real_{sid}_{run}.npy", zr_sub)
            np.save(f"{CACHE_DIR}/z_shuf_{sid}_{run}.npy", zs_sub)
            mr['gw'] = gw_z(D1_sub, zr_sub)
            ms['gw'] = gw_z(D1_sub, zs_sub)
            for k in METRICS:
                s_real[k].append(mr[k]); s_shuf[k].append(ms[k])
        except Exception as e:
            print(f"    [err] {sid} run{run}: {e}")
    del m; gc.collect()
    if len(s_real['corr']) >= 3:
        samples_data[sid] = {'real': s_real, 'shuf': s_shuf}
        print(f"  {sid}: n={len(s_real['corr'])}  "
              f"corr={np.nanmean(s_real['corr']):.3f}/{np.nanmean(s_shuf['corr']):.3f}  "
              f"kl_adj={np.nanmean(s_real['kl_adj']):.3f}/{np.nanmean(s_shuf['kl_adj']):.3f}  "
              f"wass={np.nanmean(s_real['wasserstein']):.3f}/{np.nanmean(s_shuf['wasserstein']):.3f}  "
              f"gw={np.nanmean(s_real['gw']):.3f}/{np.nanmean(s_shuf['gw']):.3f}", flush=True)
    else:
        print(f"  {sid}: not enough valid runs")

rows = []
for sid, pack in samples_data.items():
    for run_i in range(len(pack['real']['corr'])):
        for m in METRICS:
            rows.append({'sample': sid, 'run': run_i, 'metric': m,
                         'real': pack['real'][m][run_i], 'shuffle': pack['shuf'][m][run_i]})
pd.DataFrame(rows).to_csv(f"{OUT_DIR}/panelB_metrics_with_gw_z.csv", index=False)

# ==================== Plot the 1×4 paired-line figure ====================
print("[2/2] plotting the 1×4 paired-line figure ...")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'font.size': 11, 'axes.linewidth': 1.0,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})

MAIN_METRICS = ['corr', 'kl_adj', 'wasserstein', 'gw']
MAIN_TITLES = {'corr': 'Correlation', 'kl_adj': 'KL (adj)',
               'wasserstein': 'Wasserstein (edge length)',
               'gw': 'Gromov–Wasserstein (z-embedding)'}
MAIN_DIR = {'corr': 'greater', 'kl_adj': 'less', 'wasserstein': 'less', 'gw': 'less'}

fig, axes = plt.subplots(1, 4, figsize=(8.8, 4.95))
labels = list(samples_data.keys())
for ax, m in zip(axes, MAIN_METRICS):
    diffs = []
    for k, s in enumerate(labels):
        rm = np.nanmean(samples_data[s]['real'][m])
        sm = np.nanmean(samples_data[s]['shuf'][m])
        good = (rm > sm) if MAIN_DIR[m] == 'greater' else (rm < sm)
        diffs.append(rm - sm)
        ax.plot([1, 2], [rm, sm], '-o',
                color='#009E73' if good else '#D55E00',
                alpha=0.85, linewidth=2.0, markersize=8, zorder=3,
                markeredgecolor='white', markeredgewidth=0.6)
    d = np.array(diffs) if MAIN_DIR[m] == 'greater' else -np.array(diffs)
    try:
        p = wilcoxon(d, alternative='greater')[1] if len(d) >= 2 else np.nan
    except Exception:
        p = np.nan
    nwin = int((d > 0).sum())
    pstr = f'paired P={p:.3f}' if not np.isnan(p) else ''
    ax.text(0.5, 0.97, f'{pstr}\n({nwin}/{len(d)} consistent)',
            transform=ax.transAxes, ha='center', va='top', fontsize=11,
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))
    ax.set_xlim(0.6, 2.4)
    ax.set_xticks([1, 2]); ax.set_xticklabels(['Real', 'Shuffle'], fontsize=12)
    ax.set_title(MAIN_TITLES[m], fontsize=12)
    ax.tick_params(labelsize=11)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
fig.suptitle('Paired per-sample comparison (lines = samples)', fontsize=14)
fig.tight_layout(rect=[0, 0.02, 1, 0.93])
for ext in ("png", "pdf"):
    fig.savefig(f'{OUT_DIR}/fig_B_main_paired_lines_with_gw_z.{ext}', dpi=200,
                bbox_inches='tight')
plt.close(fig)
print(f"  saved: {OUT_DIR}/fig_B_main_paired_lines_with_gw_z.png/.pdf")
print(f"  data:   {OUT_DIR}/panelB_metrics_with_gw_z.csv")
print(f"  cache:  {CACHE_DIR}")

print("\n=== per-sample mean of 4 metrics real vs shuffle ===")
for sid in labels:
    line = f"  {sid}:"
    for m in MAIN_METRICS:
        line += f"  {m}={np.nanmean(samples_data[sid]['real'][m]):.3f}/{np.nanmean(samples_data[sid]['shuf'][m]):.3f}"
    print(line)
