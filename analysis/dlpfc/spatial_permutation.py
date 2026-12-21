#!/usr/bin/env python3
"""T-GRAASP adjacency-distribution metrics: Wasserstein / KL / JSD / Pearson / Spearman on edge weights."""
import numpy as np, pandas as pd, re, os, sys, warnings, gc, random
warnings.filterwarnings("ignore")
import torch
from sklearn.metrics import pairwise_distances
from scipy.stats import wasserstein_distance, pearsonr, spearmanr, entropy
from scipy.spatial.distance import jensenshannon

# ---- Patch knn_graph ----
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
    return torch.tensor([src, tgt], dtype=torch.long).to(x.device)
torch_geometric.nn.knn_graph = _knn_fallback
torch_geometric.nn.pool.knn_graph = _knn_fallback
_pyg_pool.knn_graph = _knn_fallback

sys.path.insert(0, '/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP')
from tgraasp.models import STx_encoder, STx_discriminator, STx_ARGVA
from tgraasp.utils import load_ppi_connectivity

# ==================== config ====================
RAW_DIR   = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw/"
PPI_PATH  = "/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/PPI/PPI.connect1_400.txt"
REAL_DIR  = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/test_result/"
SHUF_DIR  = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/shuffle_result/"
OUT_DIR   = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/ARVGA/adj_distribution_output/"
SAMPLE_ID = "151676"
RUN_START = 11
RUN_END   = 100
SEED      = 42
DEVICE    = "cuda:0"
N_SAMPLE  = 20000   # number of edges sampled per model (avoid the full matrix being too slow)
os.makedirs(OUT_DIR, exist_ok=True)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
set_seed(SEED)

# ==================== utils ====================
def hist_kl(p, q, bins=50):
    """KL divergence (based on histogram probabilities)"""
    # bin using the joint range
    all_min = min(p.min(), q.min()); all_max = max(p.max(), q.max())
    edges = np.linspace(all_min, all_max, bins+1)
    hp, _ = np.histogram(p, bins=edges)
    hq, _ = np.histogram(q, bins=edges)
    pp = hp / hp.sum(); pq = hq / hq.sum()
    pp = pp + 1e-12; pq = pq + 1e-12
    return entropy(pp, pq)

def hist_jsd(p, q, bins=50):
    """JSD (histogram-based)"""
    all_min = min(p.min(), q.min()); all_max = max(p.max(), q.max())
    edges = np.linspace(all_min, all_max, bins+1)
    hp, _ = np.histogram(p, bins=edges)
    hq, _ = np.histogram(q, bins=edges)
    pp = hp / hp.sum(); pq = hq / hq.sum()
    return jensenshannon(pp, pq)

def hist_wasserstein(p, q, bins=50):
    """Wasserstein (distance after histogram binning, faster)"""
    all_min = min(p.min(), q.min()); all_max = max(p.max(), q.max())
    edges = np.linspace(all_min, all_max, bins+1)
    centers = (edges[:-1] + edges[1:]) / 2
    hp, _ = np.histogram(p, bins=edges)
    hq, _ = np.histogram(q, bins=edges)
    pp = hp / hp.sum(); pq = hq / hq.sum()
    return wasserstein_distance(centers, centers, pp, pq)

# ==================== load data ====================
print("[1/4] loading data ...")
tr=[]
with open(f'{RAW_DIR}/{SAMPLE_ID}_truth.txt') as f:
    for line in f:
        m=re.findall(r'\"([^\"]*)\"', line)
        if len(m)>=3 and m[0]!='barcode':
            try: tr.append({'barcode':m[1],'layer':int(m[2])})
            except: pass
truth=pd.DataFrame(tr).set_index('barcode')
pos=pd.read_csv(f'{RAW_DIR}/{SAMPLE_ID}_position.txt',sep=r'\s+',header=0,index_col=0)
common=truth.index.intersection(pos.index); truth=truth.loc[common]
coord=pos.loc[common].iloc[:,[4,5]].values.astype(float)
nodes=pd.read_csv(f'{RAW_DIR}/{SAMPLE_ID}_hvg_counts.txt',sep=r'\s+',header=0,index_col=0)
x=torch.tensor(nodes.loc[:,common].values,dtype=torch.float).T; N=x.shape[1]
print(f"  spots={len(coord)}, genes={N}")

dst=pairwise_distances(coord); cut=torch.sort(torch.tensor(dst[:,100]))[0][6].item()+5
adj_true=(dst<cut).astype(float)
con=load_ppi_connectivity(PPI_PATH,N).to(DEVICE)

# sample true upper-triangular edge weights (truth is 0/1, take the upper triangle)
triu_mask = np.triu(np.ones_like(adj_true), k=1).astype(bool)
true_weights = adj_true[triu_mask]
print(f"  true upper-triangular edge count: {len(true_weights)}")

# ==================== model ====================
def build_model():
    return STx_ARGVA(
        STx_encoder(in_channels=N,hidden_channels=96,out_channels=16,m=7,l=3,K=3,connect=con,pi=0.75,n_heads=8),
        STx_discriminator(16,8,1), l=3).to(DEVICE)

def predict(path):
    m=build_model(); m.load_state_dict(torch.load(path,map_location=DEVICE),strict=True); m.eval()
    with torch.no_grad():
        x_dev=x.to(DEVICE)
        z,_=m.encode(None,x_dev,None,None,None,None)
        ap=m.decoder.forward_all(z).cpu().numpy()
    del m,z,x_dev; gc.collect()
    return (ap+ap.T)/2.0

# ==================== main loop ====================
print(f"[2/4] loading models run{RUN_START}-{RUN_END} ...")
real_wass=[]; real_kl=[]; real_jsd=[]; real_pear=[]; real_spear=[]
shuf_wass=[]; shuf_kl=[]; shuf_jsd=[]; shuf_pear=[]; shuf_spear=[]

for run in range(RUN_START, RUN_END+1):
    rp=f'{REAL_DIR}/best_model_knn_noy_run{run}.pkl'
    sp=f'{SHUF_DIR}/best_model_knn_noy_run{run}_shuffle.pkl'
    if not os.path.exists(rp) or not os.path.exists(sp): continue
    try:
        ar=predict(rp); as_=predict(sp)
        # sample upper-triangular predicted weights (aligned with truth)
        rng = np.random.default_rng(SEED+run)
        idx = rng.choice(len(true_weights), min(N_SAMPLE, len(true_weights)), replace=False)
        # true weights (at the sampled positions)
        # predicted upper-triangular weights
        pred_weights_r = ar[triu_mask][idx]
        pred_weights_s = as_[triu_mask][idx]
        # true weights at the sampled positions
        t_idx = np.where(triu_mask.ravel())[0][idx]
        true_sample = adj_true.ravel()[t_idx]

        # distribution metrics (predicted vs true)
        real_wass.append(hist_wasserstein(true_sample, pred_weights_r))
        real_kl.append(hist_kl(true_sample, pred_weights_r))
        real_jsd.append(hist_jsd(true_sample, pred_weights_r))
        # correlation (predicted vs true, sampled positions)
        real_pear.append(pearsonr(true_sample, pred_weights_r)[0])
        real_spear.append(spearmanr(true_sample, pred_weights_r)[0])

        shuf_wass.append(hist_wasserstein(true_sample, pred_weights_s))
        shuf_kl.append(hist_kl(true_sample, pred_weights_s))
        shuf_jsd.append(hist_jsd(true_sample, pred_weights_s))
        shuf_pear.append(pearsonr(true_sample, pred_weights_s)[0])
        shuf_spear.append(spearmanr(true_sample, pred_weights_s)[0])

        if run%10==0: print(f"  run{run} done (n={len(real_wass)})")
    except Exception as e:
        print(f"  run{run} skipped: {e}")
n=len(real_wass)
print(f"  done: real={n}")

# ==================== summary ====================
print("[3/4] summarizing ...")
from scipy.stats import mannwhitneyu
print(f"\n{'Metric':<15} {'Real':>12} {'Shuffle':>12} {'Direction':>8} {'p-value':>10}")
print("-"*65)
metrics = [
    ('Wasserstein', real_wass, shuf_wass, 'lower is better'),
    ('KL', real_kl, shuf_kl, 'lower is better'),
    ('JSD', real_jsd, shuf_jsd, 'lower is better'),
    ('Pearson', real_pear, shuf_pear, 'higher is better'),
    ('Spearman', real_spear, shuf_spear, 'higher is better'),
]
summary = {}
for name, rv, sv, direction in metrics:
    alt = 'less' if 'lower' in direction else 'greater'
    p = mannwhitneyu(rv, sv, alternative=alt)[1]
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else ''))
    print(f"{name:<15} {np.mean(rv):>10.4f}±{np.std(rv):.4f} {np.mean(sv):>10.4f}±{np.std(sv):.4f} {direction:>8} {p:>8.2e} {sig}")
    summary[name] = {'real':float(np.mean(rv)),'real_std':float(np.std(rv)),
                     'shuffle':float(np.mean(sv)),'shuffle_std':float(np.std(sv)),'p':float(p)}

import json
json.dump(summary, open(f'{OUT_DIR}/distribution_metrics.json','w'), indent=2)

# ==================== plotting ====================
print("[4/4] plotting ...")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'figure.dpi':200,'savefig.dpi':200})
REAL_C='#0072B2'; SHUF_C='#999999'

fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
for ax, (name, rv, sv, direction) in zip(axes, metrics):
    bp = ax.boxplot([rv, sv], tick_labels=['Real','Shuffle'], patch_artist=True, widths=0.5,
                    medianprops={'color':'black','linewidth':1.2},
                    flierprops={'marker':'o','markersize':2})
    for patch,c in zip(bp['boxes'],[REAL_C,SHUF_C]):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    p = summary[name]['p']
    pstr = f"P={p:.1e}" if p>=0.0001 else 'P<0.0001'
    ax.text(0.5, 0.95, pstr, transform=ax.transAxes, ha='center', fontsize=9,
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))
    ax.set_title(f'{name}', fontsize=10)
    ax.set_ylabel('Value', fontsize=8)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

fig.suptitle(f'Adjacency weight distribution: Model vs True (N={n} runs)', fontsize=12)
fig.tight_layout()
fig.savefig(f'{OUT_DIR}/fig_adj_distribution.png', dpi=200, bbox_inches='tight')
fig.savefig(f'{OUT_DIR}/fig_adj_distribution.pdf', dpi=200, bbox_inches='tight')
plt.close(fig)
print(f"  figure saved: {OUT_DIR}/fig_adj_distribution.png")

# extra: plot a distribution comparison (using run11)
ar = predict(f'{REAL_DIR}/best_model_knn_noy_run11.pkl')
as_ = predict(f'{SHUF_DIR}/best_model_knn_noy_run11_shuffle.pkl')
fig, ax = plt.subplots(figsize=(6,4))
ax.hist(true_weights[true_weights>0], bins=30, alpha=0.6, color='black', label='True edges', density=True)
ax.hist(ar[triu_mask], bins=50, alpha=0.5, color=REAL_C, label='Real pred', density=True)
ax.hist(as_[triu_mask], bins=50, alpha=0.5, color=SHUF_C, label='Shuffle pred', density=True)
ax.set_xlabel('Edge weight', fontsize=10)
ax.set_ylabel('Density', fontsize=10)
ax.set_title('Edge weight distribution (run11)', fontsize=11)
ax.legend(frameon=False)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(f'{OUT_DIR}/fig_edge_weight_dist.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print(f"  distribution comparison figure saved: {OUT_DIR}/fig_edge_weight_dist.png")

print(f"\nall outputs saved to: {OUT_DIR}")
