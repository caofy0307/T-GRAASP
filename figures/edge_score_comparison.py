#!/usr/bin/env python3
"""T-GRAASP edge-score comparison: real vs shuffled graphs."""
import numpy as np, pandas as pd, re, os, sys, warnings, gc, random
warnings.filterwarnings("ignore")
import torch
from sklearn.metrics import pairwise_distances
from scipy.stats import mannwhitneyu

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

# ==================== Config ====================
RAW_DIR   = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw/"
PPI_PATH  = "/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/PPI/PPI.connect1_400.txt"
REAL_DIR  = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/test_result/"
SHUF_DIR  = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/shuffle_result/"
OUT_DIR   = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/ARVGA/edge_score_output/"
SAMPLE_ID = "151676"
RUN_START = 11
RUN_END   = 100
SEED      = 42
DEVICE    = "cuda:0"
os.makedirs(OUT_DIR, exist_ok=True)

# ==================== Load data ====================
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

# true adjacency
dst=pairwise_distances(coord); cut=torch.sort(torch.tensor(dst[:,100]))[0][6].item()+5
adj_true=(dst<cut).astype(int)

# sampling: true edges + non-edges (equal counts)
triu=np.triu(adj_true,k=1)
pos_edges=np.argwhere(triu>0)
rng=np.random.default_rng(SEED)
neg_edges=set()
while len(neg_edges)<len(pos_edges):
    i,j=rng.integers(0,len(coord),2)
    if i==j: continue
    if i>j: i,j=j,i
    if adj_true[i,j]==0: neg_edges.add((int(i),int(j)))
neg_edges=np.array(list(neg_edges))
print(f"  true edges: {len(pos_edges)}, non-edges: {len(neg_edges)}")

con=load_ppi_connectivity(PPI_PATH,N).to(DEVICE)

# ==================== Model ====================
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

# ==================== Main loop ====================
print(f"[2/4] loading models run{RUN_START}-{RUN_END} ...")
real_edge_scores=[]; real_nonedges_scores=[]
shuf_edge_scores=[]; shuf_nonedges_scores=[]
real_auc=[]; shuf_auc=[]

for run in range(RUN_START, RUN_END+1):
    rp=f'{REAL_DIR}/best_model_knn_noy_run{run}.pkl'
    sp=f'{SHUF_DIR}/best_model_knn_noy_run{run}_shuffle.pkl'
    if not os.path.exists(rp) or not os.path.exists(sp): continue
    try:
        ar=predict(rp); as_=predict(sp)
        # Real edge/non-edge scores
        re_scores = ar[pos_edges[:,0],pos_edges[:,1]]
        rn_scores = ar[neg_edges[:,0],neg_edges[:,1]]
        real_edge_scores.append(re_scores.mean())
        real_nonedges_scores.append(rn_scores.mean())
        # Shuffle edge/non-edge scores
        se_scores = as_[pos_edges[:,0],pos_edges[:,1]]
        sn_scores = as_[neg_edges[:,0],neg_edges[:,1]]
        shuf_edge_scores.append(se_scores.mean())
        shuf_nonedges_scores.append(sn_scores.mean())
        # AUC
        from sklearn.metrics import roc_auc_score
        link_y=np.concatenate([np.ones(len(pos_edges)),np.zeros(len(neg_edges))])
        real_auc.append(roc_auc_score(link_y, np.concatenate([re_scores, rn_scores])))
        shuf_auc.append(roc_auc_score(link_y, np.concatenate([se_scores, sn_scores])))
        if run%10==0: print(f"  run{run} done (n={len(real_edge_scores)})")
    except Exception as e:
        print(f"  run{run} skipped: {e}")
n=len(real_edge_scores)
print(f"  done: real={n}")

# ==================== Summary ====================
print("[3/4] summarizing ...")
print(f"\n{'':20s} {'Real':>10} {'Shuffle':>10} {'Diff':>10}")
print("-"*55)
print(f"{'True-edge score':<20} {np.mean(real_edge_scores):>10.4f} {np.mean(shuf_edge_scores):>10.4f} {np.mean(real_edge_scores)-np.mean(shuf_edge_scores):>+10.4f}")
print(f"{'Non-edge score':<20} {np.mean(real_nonedges_scores):>10.4f} {np.mean(shuf_nonedges_scores):>10.4f} {np.mean(real_nonedges_scores)-np.mean(shuf_nonedges_scores):>+10.4f}")
print(f"{'Edge-nonedge gap':<20} {np.mean(real_edge_scores)-np.mean(real_nonedges_scores):>10.4f} {np.mean(shuf_edge_scores)-np.mean(shuf_nonedges_scores):>10.4f}")
print(f"{'Link AUC':<20} {np.mean(real_auc):>10.4f} {np.mean(shuf_auc):>10.4f}")

# statistical tests
p_edge = mannwhitneyu(real_edge_scores, shuf_edge_scores, alternative='greater')[1]
p_nonedges = mannwhitneyu(real_nonedges_scores, shuf_nonedges_scores, alternative='less')[1]
print(f"\ntrue edges Real>Shuffle: P={p_edge:.2e}")
print(f"non-edges Real<Shuffle: P={p_nonedges:.2e}")

# save statistics
df=pd.DataFrame({
    'real_edge_score': real_edge_scores, 'shuf_edge_score': shuf_edge_scores,
    'real_nonedges_score': real_nonedges_scores, 'shuf_nonedges_score': shuf_nonedges_scores,
    'real_auc': real_auc, 'shuf_auc': shuf_auc
})
df.to_csv(f'{OUT_DIR}/edge_score_stats.csv', index=False)

# ==================== Plotting ====================
print("[4/4] plotting ...")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'figure.dpi':200,'savefig.dpi':200})
REAL_C='#0072B2'; SHUF_C='#999999'; EDGE_C='#D55E00'

# ---- Fig: 1x4 layout, each panel height:width ≈ 2:1 (half-square), P1+P2 and P3+P4 each form a 1:1 square ----
# each panel width:height = 1:2 (tall and narrow), two panels side by side = 1:1
# set height=6, each panel data area width ≈ 2.6, two = 5.2 close to height 6 (then tighten spacing)
fig = plt.figure(figsize=(14, 6))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.45)
axes = [fig.add_subplot(gs[0, i]) for i in range(4)]

# Panel 1: true-edge scores Real vs Shuffle boxplot
ax=axes[0]
bp=ax.boxplot([real_edge_scores, shuf_edge_scores], tick_labels=['Real','Shuffle'],
              patch_artist=True, widths=0.5, medianprops={'color':'black','linewidth':1.2},
              flierprops={'marker':'o','markersize':3})
for patch,c in zip(bp['boxes'],[REAL_C,SHUF_C]):
    patch.set_facecolor(c); patch.set_alpha(0.7)
pstr=f"P={p_edge:.1e}" if p_edge>=0.0001 else 'P<0.0001'
ax.text(0.5,0.95,pstr,transform=ax.transAxes,ha='center',fontsize=10,
        bbox=dict(facecolor='white',edgecolor='none',alpha=0.8))
ax.set_title('True edges: predicted score',fontsize=10)
ax.set_ylabel('Predicted interaction score',fontsize=9)
ax.spines['top'].set_visible(True); ax.spines['right'].set_visible(True)

# Panel 2: non-edge scores Real vs Shuffle boxplot
ax=axes[1]
bp=ax.boxplot([real_nonedges_scores, shuf_nonedges_scores], tick_labels=['Real','Shuffle'],
              patch_artist=True, widths=0.5, medianprops={'color':'black','linewidth':1.2},
              flierprops={'marker':'o','markersize':3})
for patch,c in zip(bp['boxes'],[REAL_C,SHUF_C]):
    patch.set_facecolor(c); patch.set_alpha(0.7)
pstr=f"P={p_nonedges:.1e}" if p_nonedges>=0.0001 else 'P<0.0001'
ax.text(0.5,0.95,pstr,transform=ax.transAxes,ha='center',fontsize=10,
        bbox=dict(facecolor='white',edgecolor='none',alpha=0.8))
ax.set_title('Non-edges: predicted score',fontsize=10)
ax.set_ylabel('Predicted interaction score',fontsize=9)
ax.spines['top'].set_visible(True); ax.spines['right'].set_visible(True)

# Panel 3: Real edge vs non-edge score distributions (histograms)
ax=axes[2]
# use run11 for display
ar=predict(f'{REAL_DIR}/best_model_knn_noy_run11.pkl')
re_all = ar[pos_edges[:,0],pos_edges[:,1]]
rn_all = ar[neg_edges[:,0],neg_edges[:,1]]
ax.hist(re_all, bins=40, alpha=0.6, color=EDGE_C, label='True edges', density=True)
ax.hist(rn_all, bins=40, alpha=0.5, color=REAL_C, label='Non-edges', density=True)
ax.set_title('Real: score distribution',fontsize=10)
ax.set_xlabel('Predicted score',fontsize=9)
ax.legend(frameon=False)
ax.spines['top'].set_visible(True); ax.spines['right'].set_visible(True)

# Panel 4: Shuffle edge vs non-edge score distributions (histograms)
ax=axes[3]
as_=predict(f'{SHUF_DIR}/best_model_knn_noy_run11_shuffle.pkl')
se_all = as_[pos_edges[:,0],pos_edges[:,1]]
sn_all = as_[neg_edges[:,0],neg_edges[:,1]]
ax.hist(se_all, bins=40, alpha=0.6, color=EDGE_C, label='True edges', density=True)
ax.hist(sn_all, bins=40, alpha=0.5, color=SHUF_C, label='Non-edges', density=True)
ax.set_title('Shuffle: score distribution',fontsize=10)
ax.set_xlabel('Predicted score',fontsize=9)
ax.legend(frameon=False)
ax.spines['top'].set_visible(True); ax.spines['right'].set_visible(True)

fig.suptitle(f'Edge score comparison: Real vs Shuffle (N={n} runs)', fontsize=12, y=1.05)
fig.tight_layout(rect=[0, 0.02, 1, 0.95])
fig.savefig(f'{OUT_DIR}/fig_edge_scores.png', dpi=200, bbox_inches='tight')
fig.savefig(f'{OUT_DIR}/fig_edge_scores.pdf', dpi=200, bbox_inches='tight')
plt.close(fig)
print(f"\nfigure saved: {OUT_DIR}/fig_edge_scores.png")

print(f"\n=== Summary ===")
print(f"true edges Real>Shuffle: {np.mean(real_edge_scores):.4f} vs {np.mean(shuf_edge_scores):.4f}, P={p_edge:.2e}")
print(f"non-edges Real<Shuffle:   {np.mean(real_nonedges_scores):.4f} vs {np.mean(shuf_nonedges_scores):.4f}, P={p_nonedges:.2e}")
print(f"Real edge-nonedge gap: {np.mean(real_edge_scores)-np.mean(real_nonedges_scores):.4f}")
print(f"Shuffle edge-nonedge gap: {np.mean(shuf_edge_scores)-np.mean(shuf_nonedges_scores):.4f}")
