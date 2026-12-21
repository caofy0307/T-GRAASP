#!/usr/bin/env python3
"""Correlation (z-score + Spearman), KL, Wasserstein."""
import numpy as np, pandas as pd, re, os, sys, warnings, gc, random
warnings.filterwarnings("ignore")
import torch
from sklearn.metrics import pairwise_distances, roc_auc_score
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wasserstein_distance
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
    return torch.tensor([src, tgt], dtype=torch.long, device=x.device)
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
OUT_DIR   = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/ARVGA/two_panel_output/"
SEED      = 42
DEVICE    = "cuda:0"
N_SAMPLE_EDGE = 5000
os.makedirs(OUT_DIR, exist_ok=True)

# Main sample (151676): filenames have no sample ID, run11-100
MAIN_SAMPLE = "151676"
MAIN_REAL = REAL_DIR      # best_model_knn_noy_run{11-100}.pkl
MAIN_SHUF = SHUF_DIR
MAIN_START, MAIN_END = 11, 100

# Additional samples: filenames include the sample ID
OTHER_SAMPLES = ["151507", "151508", "151509", "151673", "151674", "151675", "151676"]
OTHER_RUNS = range(11, 21)  # 10 runs per additional sample

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
set_seed(SEED)

# ==================== Utilities ====================
def load_sample(sample_id):
    tr=[]
    with open(f'{RAW_DIR}/{sample_id}_truth.txt') as f:
        for line in f:
            m=re.findall(r'\"([^\"]*)\"', line)
            if len(m)>=3 and m[0]!='barcode':
                try: tr.append({'barcode':m[1],'layer':int(m[2])})
                except: pass
    truth=pd.DataFrame(tr).set_index('barcode')
    pos=pd.read_csv(f'{RAW_DIR}/{sample_id}_position.txt',sep=r'\s+',header=0,index_col=0)
    common=truth.index.intersection(pos.index); truth=truth.loc[common]
    coord=pos.loc[common].iloc[:,[4,5]].values.astype(float)
    y=np.array([f'L{int(l)}' for l in truth['layer'].values])
    nodes=pd.read_csv(f'{RAW_DIR}/{sample_id}_hvg_counts.txt',sep=r'\s+',header=0,index_col=0)
    x=torch.tensor(nodes.loc[:,common].values,dtype=torch.float).T
    N=x.shape[1]
    dst=pairwise_distances(coord); cut=torch.sort(torch.tensor(dst[:,100]))[0][6].item()+5
    adj_true=(dst<cut).astype(float)
    triu=np.triu(adj_true,k=1); pos_edges=np.argwhere(triu>0)
    rng=np.random.default_rng(SEED); neg_edges=set()
    while len(neg_edges)<len(pos_edges):
        i,j=rng.integers(0,len(coord),2)
        if i==j: continue
        if i>j: i,j=j,i
        if adj_true[i,j]==0: neg_edges.add((int(i),int(j)))
    neg_edges=np.array(list(neg_edges))
    con=load_ppi_connectivity(PPI_PATH,N).to(DEVICE)
    return dict(x=x,y=y,coord=coord,adj_true=adj_true,N=N,con=con,
                pos_edges=pos_edges,neg_edges=neg_edges,
                link_y=np.concatenate([np.ones(len(pos_edges)),np.zeros(len(neg_edges))]))

def fold_block(W, labels):
    W = np.asarray(W, float); labels = np.asarray(labels)
    Wm = (W+W.T)/2.0; np.fill_diagonal(Wm,0)
    P_df = pd.get_dummies(labels)
    P = P_df.values.astype(float)
    obs = P.T@Wm@P; k = obs.sum(axis=1); total=k.sum()
    exp = np.outer(k,k)/(total+1e-12)
    fold = obs/(exp+1e-12)
    return pd.DataFrame(fold, index=P_df.columns, columns=P_df.columns)

def build_model(N, con):
    return STx_ARGVA(
        STx_encoder(in_channels=N,hidden_channels=96,out_channels=16,m=7,l=3,K=3,connect=con,pi=0.75,n_heads=8),
        STx_discriminator(16,8,1), l=3).to(DEVICE)

def predict(path, refs):
    m=build_model(refs["N"],refs["con"]); m.load_state_dict(torch.load(path,map_location=DEVICE),strict=True); m.eval()
    with torch.no_grad():
        x_dev=refs["x"].to(DEVICE)
        z,_=m.encode(None,x_dev,None,None,None,None)
        ap=m.decoder.forward_all(z).cpu().numpy()
    del m,z,x_dev; gc.collect()
    return (ap+ap.T)/2.0

def zscore_block_np(W, labels):
    """z-score block matrix (numpy)"""
    W = np.asarray(W, float); labels = np.asarray(labels)
    Wm = (W+W.T)/2.0; np.fill_diagonal(Wm,0)
    P_df = pd.get_dummies(labels); P = P_df.values.astype(float)
    obs = P.T@Wm@P; k = obs.sum(axis=1); total=k.sum()
    exp = np.outer(k,k)/(total+1e-12)
    return pd.DataFrame((obs-exp)/(np.sqrt(exp)+1e-12), index=P_df.columns, columns=P_df.columns)

def block_metrics(true_adj, pred_adj, labels):
    """correlation (z-score + Spearman), KL, Wasserstein (on the z-score block matrix)"""
    PHYSICAL = ['L1','L2','L3','L4','L5','L6','L0']
    B_true = zscore_block_np(true_adj, labels)
    B_pred = zscore_block_np(pred_adj, labels)
    # reorder to physical order
    present = [n for n in PHYSICAL if n in B_true.index]
    B_true = B_true.loc[present, present]
    B_pred = B_pred.reindex(index=present, columns=present)
    # upper triangle
    C = len(B_true)
    triu = np.triu_indices(C, k=1)
    vt, vp = B_true.values[triu], B_pred.values[triu]
    out = {}
    out['corr'] = spearmanr(vt, vp)[0]   # z-score + Spearman (best method)
    # KL / Wasserstein (convert to probabilities)
    pt = np.abs(vt)+1e-12; pt = pt/pt.sum()
    pp = np.abs(vp)+1e-12; pp = pp/pp.sum()
    out['kl'] = float(np.sum(pt*np.log((pt+1e-12)/(pp+1e-12))))
    out['wasserstein'] = wasserstein_distance(vt, vp)
    return out

# ==================== Panel A: 151676 edge/non-edge ====================
print("[1/3] Panel A: 151676 edge/non-edge prediction scores ...")
refs_main = load_sample(MAIN_SAMPLE)
real_edge, real_nonedge = [], []
shuf_edge, shuf_nonedge = [], []
real_auc, shuf_auc = [], []

for run in range(MAIN_START, MAIN_END+1):
    rp=f'{MAIN_REAL}/best_model_knn_noy_run{run}.pkl'
    sp=f'{MAIN_SHUF}/best_model_knn_noy_run{run}_shuffle.pkl'
    if not os.path.exists(rp) or not os.path.exists(sp): continue
    try:
        ar=predict(rp,refs_main); as_=predict(sp,refs_main)
        pe,ne = refs_main["pos_edges"], refs_main["neg_edges"]
        real_edge.append(np.mean(ar[pe[:,0],pe[:,1]]))
        real_nonedge.append(np.mean(ar[ne[:,0],ne[:,1]]))
        shuf_edge.append(np.mean(as_[pe[:,0],pe[:,1]]))
        shuf_nonedge.append(np.mean(as_[ne[:,0],ne[:,1]]))
        sr=np.concatenate([ar[pe[:,0],pe[:,1]], ar[ne[:,0],ne[:,1]]])
        ss=np.concatenate([as_[pe[:,0],pe[:,1]], as_[ne[:,0],ne[:,1]]])
        real_auc.append(roc_auc_score(refs_main["link_y"],sr))
        shuf_auc.append(roc_auc_score(refs_main["link_y"],ss))
    except Exception as e:
        pass
    if run%10==0: print(f"  run{run} done (n={len(real_edge)})")
nA=len(real_edge)
print(f"  Panel A done: real={nA} runs")

p_edge=mannwhitneyu(real_edge,shuf_edge,alternative='greater')[1]
p_nonedge=mannwhitneyu(real_nonedge,shuf_nonedge,alternative='less')[1]
print(f"  true edges Real>Shuffle: P={p_edge:.2e}")
print(f"  non-edges Real<Shuffle:   P={p_nonedge:.2e}")

# ==================== Panel B: multi-sample 3 metrics ====================
print("[2/3] Panel B: multi-sample correlation/KL/Wasserstein ...")
samples_data = {}  # sample -> {metric: {real:[], shuffle:[]}}
for sid in OTHER_SAMPLES:
    try:
        refs = load_sample(sid)
    except Exception as e:
        print(f"  [skip] {sid}: {e}")
        continue
    s_real = {k:[] for k in ['corr','kl','wasserstein']}
    s_shuf = {k:[] for k in ['corr','kl','wasserstein']}
    for run in OTHER_RUNS:
        rp=f'{REAL_DIR}/best_model_knn_noy_{sid}_run{run}.pkl'
        sp=f'{SHUF_DIR}/best_model_knn_noy_{sid}_run{run}_shuffle.pkl'
        if not os.path.exists(rp) or not os.path.exists(sp): continue
        try:
            ar=predict(rp,refs); as_=predict(sp,refs)
            mr = block_metrics(refs["adj_true"], ar, refs["y"])
            ms = block_metrics(refs["adj_true"], as_, refs["y"])
            for k in s_real: s_real[k].append(mr[k])
            for k in s_shuf: s_shuf[k].append(ms[k])
        except Exception as e:
            print(f"    [err] {sid} run{run}: {e}")
    if len(s_real['corr']) >= 3:
        samples_data[sid] = {'real':s_real,'shuf':s_shuf}
        print(f"  {sid}: real={len(s_real['corr'])} runs, "
              f"corr={np.mean(s_real['corr']):.3f} vs {np.mean(s_shuf['corr']):.3f}, "
              f"kl={np.mean(s_real['kl']):.3f} vs {np.mean(s_shuf['kl']):.3f}, "
              f"wass={np.mean(s_real['wasserstein']):.3f} vs {np.mean(s_shuf['wasserstein']):.3f}")
    else:
        print(f"  {sid}: not enough valid runs ({len(s_real['corr'])})")

print(f"  done: {len(samples_data)} additional samples")

# ==================== Plotting ====================
print("[3/3] plotting ...")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'figure.dpi':200,'savefig.dpi':200})
REAL_C='#0072B2'; SHUF_C='#999999'

# Overall layout: Panel A on the left (1x2 boxplots, square), Panel B on the right (1x3 boxplots)
fig = plt.figure(figsize=(14, 6))
gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 1.1], wspace=0.25)

# --- Panel A: 1x2 (two boxplots forming a square) ---
gsA = gs[0,0].subgridspec(1, 2, wspace=0.3)
axA1 = fig.add_subplot(gsA[0,0])
axA2 = fig.add_subplot(gsA[0,1])

# A1: true-edge scores
bp = axA1.boxplot([real_edge, shuf_edge], tick_labels=['Real','Shuffle'], patch_artist=True, widths=0.5,
                  medianprops={'color':'black','linewidth':1.3}, flierprops={'marker':'o','markersize':2})
for patch,c in zip(bp['boxes'],[REAL_C,SHUF_C]):
    patch.set_facecolor(c); patch.set_alpha(0.75)
pstr=f'P={p_edge:.1e}' if p_edge>=0.0001 else 'P<0.0001'
axA1.text(0.5,0.95,pstr,transform=axA1.transAxes,ha='center',fontsize=9,
          bbox=dict(facecolor='white',edgecolor='none',alpha=0.8))
axA1.set_title('True edges\npredicted score',fontsize=10)
axA1.set_ylabel('Predicted score',fontsize=9)
axA1.spines['top'].set_visible(False); axA1.spines['right'].set_visible(False)
axA1.grid(axis='y',linestyle='--',alpha=0.3)

# A2: non-edge scores
bp = axA2.boxplot([real_nonedge, shuf_nonedge], tick_labels=['Real','Shuffle'], patch_artist=True, widths=0.5,
                  medianprops={'color':'black','linewidth':1.3}, flierprops={'marker':'o','markersize':2})
for patch,c in zip(bp['boxes'],[REAL_C,SHUF_C]):
    patch.set_facecolor(c); patch.set_alpha(0.75)
pstr=f'P={p_nonedge:.1e}' if p_nonedge>=0.0001 else 'P<0.0001'
axA2.text(0.5,0.95,pstr,transform=axA2.transAxes,ha='center',fontsize=9,
          bbox=dict(facecolor='white',edgecolor='none',alpha=0.8))
axA2.set_title('Non-edges\npredicted score',fontsize=10)
axA2.set_ylabel('Predicted score',fontsize=9)
axA2.spines['top'].set_visible(False); axA2.spines['right'].set_visible(False)
axA2.grid(axis='y',linestyle='--',alpha=0.3)

axA1.text(-0.15, 1.05, 'a', transform=axA1.transAxes, fontsize=14, fontweight='bold')
axA2.text(-0.15, 1.05, 'b', transform=axA2.transAxes, fontsize=14, fontweight='bold')
axA1.text(0.5, 1.12, f'151676 ({nA} runs)', transform=axA1.transAxes, ha='center', fontsize=10, fontweight='bold')

# --- Panel B: 1x3 (three metrics) ---
METRIC_TITLES = {'corr':'Correlation','kl':'KL divergence','wasserstein':'Wasserstein'}
if len(samples_data) > 0:
    gsB = gs[0,1].subgridspec(1, 3, wspace=0.35)
    for m_idx, metric in enumerate(['corr','kl','wasserstein']):
        ax = fig.add_subplot(gsB[0,m_idx])
        real_all = []; shuf_all = []; labels = []
        positions_real = []; positions_shuf = []
        pos = 1
        for sid, pack in samples_data.items():
            rv = pack['real'][metric]; sv = pack['shuf'][metric]
            real_all.append(rv); shuf_all.append(sv)
            labels.append(sid.replace('151',''))
            positions_real.append(pos); positions_shuf.append(pos+0.4)
            pos += 1.2
        data = [v for pair in zip(real_all, shuf_all) for v in pair]
        ticks = [x for pair in zip(positions_real, positions_shuf) for x in pair]
        bp = ax.boxplot(data, positions=ticks, patch_artist=True, widths=0.32,
                        medianprops={'color':'black','linewidth':1.0},
                        flierprops={'marker':'o','markersize':1.5})
        for i, patch in enumerate(bp['boxes']):
            patch.set_facecolor(REAL_C if i%2==0 else SHUF_C)
            patch.set_alpha(0.75)
        ax.set_xticks([(positions_real[i]+positions_shuf[i])/2 for i in range(len(labels))])
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(METRIC_TITLES[metric], fontsize=10)
        if m_idx == 0:
            ax.set_ylabel('Value', fontsize=9)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.grid(axis='y',linestyle='--',alpha=0.3)
        if m_idx == 2:
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor=REAL_C, label='Real'), Patch(facecolor=SHUF_C, label='Shuffle')],
                      loc='upper right', fontsize=7, frameon=False)

    axB = fig.add_subplot(gs[0,1])
    axB.text(-0.03, 1.05, 'c', transform=axB.transAxes, fontsize=14, fontweight='bold')
    axB.text(0.5, 1.10, 'Multi-sample block matrix fit', transform=axB.transAxes, ha='center', fontsize=10, fontweight='bold')
    axB.axis('off')
else:
    axB = fig.add_subplot(gs[0,1])
    axB.text(0.5, 0.5, 'No additional sample models found', transform=axB.transAxes,
             ha='center', fontsize=12, color='gray')
    axB.axis('off')

fig.savefig(f'{OUT_DIR}/fig_two_panel.png', dpi=200, bbox_inches='tight')
fig.savefig(f'{OUT_DIR}/fig_two_panel.pdf', dpi=200, bbox_inches='tight')
plt.close(fig)
print(f"  figure saved: {OUT_DIR}/fig_two_panel.png")

# save the numbers
df = pd.DataFrame({'real_edge':real_edge,'real_nonedge':real_nonedge,
                   'shuf_edge':shuf_edge,'shuf_nonedge':shuf_nonedge,
                   'real_auc':real_auc,'shuf_auc':shuf_auc})
df.to_csv(f'{OUT_DIR}/panelA_edge_scores.csv', index=False)
print(f"\n=== Summary ===")
print(f"Panel A (151676, {nA} runs):")
print(f"  true edges: Real {np.mean(real_edge):.4f}±{np.std(real_edge):.4f} vs Shuffle {np.mean(shuf_edge):.4f}±{np.std(shuf_edge):.4f} P={p_edge:.2e}")
print(f"  non-edges:   Real {np.mean(real_nonedge):.4f}±{np.std(real_nonedge):.4f} vs Shuffle {np.mean(shuf_nonedge):.4f}±{np.std(shuf_nonedge):.4f} P={p_nonedge:.2e}")
print(f"  Link AUC: Real {np.mean(real_auc):.4f} vs Shuffle {np.mean(shuf_auc):.4f}")
print(f"Panel B ({len(samples_data)} samples):")
summary_B = {}
for m in ['corr','kl','wasserstein']:
    rv=[v for p in samples_data.values() for v in p['real'][m] if not np.isnan(v)]
    sv=[v for p in samples_data.values() for v in p['shuf'][m] if not np.isnan(v)]
    rv=np.array(rv); sv=np.array(sv)
    if len(rv)==0 or len(sv)==0:
        print(f"  {m}: no valid data (real={len(rv)}, shuffle={len(sv)})")
        summary_B[m] = {'real':rv, 'shuf':sv}
        continue
    alt='greater' if m=='corr' else 'less'
    p=mannwhitneyu(rv,sv,alternative=alt)[1]
    print(f"  {m}: Real {np.mean(rv):.3f}±{np.std(rv):.3f} vs Shuffle {np.mean(sv):.3f}±{np.std(sv):.3f} P={p:.2e}")
    summary_B[m] = {'real':rv, 'shuf':sv}

# ==================== Main figure: 3-metric summary boxplots ====================
if len(samples_data) > 0:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'figure.dpi':200,'savefig.dpi':200})
    C_REAL, C_SHUF = '#0072B2', '#999999'

    # ---- Main figure: one panel per metric, Real vs Shuffle summary ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    METRIC_TITLES = {'corr':'Correlation','kl':'KL divergence','wasserstein':'Wasserstein'}
    METRIC_DIR = {'corr':'greater','kl':'less','wasserstein':'less'}

    for ax, m in zip(axes, ['corr','kl','wasserstein']):
        if m not in summary_B or len(summary_B[m]['real']) == 0:
            ax.text(0.5, 0.5, 'No data', ha='center'); continue
        rv, sv = summary_B[m]['real'], summary_B[m]['shuf']
        bp = ax.boxplot([rv, sv], tick_labels=['Real','Shuffle'], patch_artist=True, widths=0.5,
                        medianprops={'color':'black','linewidth':1.3},
                        flierprops={'marker':'o','markersize':3})
        for patch, c in zip(bp['boxes'], [C_REAL, C_SHUF]):
            patch.set_facecolor(c); patch.set_alpha(0.75)
        p = mannwhitneyu(rv, sv, alternative=METRIC_DIR[m])[1]
        pstr = f'P={p:.1e}' if p >= 0.0001 else 'P<0.0001'
        ax.text(0.5, 0.95, pstr, transform=ax.transAxes, ha='center', fontsize=10,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))
        ax.set_title(METRIC_TITLES[m], fontsize=11)
        ax.set_ylabel('Value', fontsize=9)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle='--', alpha=0.4)

    fig.suptitle(f'Block matrix fit: Real vs Shuffle (merged, {len(samples_data)} samples)', fontsize=12)
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.savefig(f'{OUT_DIR}/fig_B_main_3metrics.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/fig_B_main_3metrics.pdf', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  main figure saved: {OUT_DIR}/fig_B_main_3metrics.png")

    # ---- Supplementary figure: one panel per metric, one Real/Shuffle pair per sample ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, m in zip(axes, ['corr','kl','wasserstein']):
        labels = list(samples_data.keys())
        real_all = [samples_data[s]['real'][m] for s in labels]
        shuf_all = [samples_data[s]['shuf'][m] for s in labels]
        # interleaved layout: one Real, Shuffle pair per sample
        positions = []
        data = []
        pos = 1
        for rv, sv in zip(real_all, shuf_all):
            positions.extend([pos, pos+0.4]); data.extend([rv, sv]); pos += 1.2
        bp = ax.boxplot(data, positions=positions, patch_artist=True, widths=0.32,
                        medianprops={'color':'black','linewidth':1.0},
                        flierprops={'marker':'o','markersize':1.5})
        for i, patch in enumerate(bp['boxes']):
            patch.set_facecolor(C_REAL if i%2==0 else C_SHUF)
            patch.set_alpha(0.75)
        # add p-values per sample pair
        alt = 'greater' if m == 'corr' else 'less'
        for k, s in enumerate(labels):
            rv = np.array(samples_data[s]['real'][m]); sv = np.array(samples_data[s]['shuf'][m])
            if len(rv) >= 2 and len(sv) >= 2:
                p = mannwhitneyu(rv, sv, alternative=alt)[1]
                pstr = f"P={p:.2f}" if p >= 0.001 else 'P<0.001'
                sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'ns'))
                ax.text((k+1)+0.2, 0.97, pstr+f"\n{sig}", transform=ax.transAxes,
                        ha='center', va='top', fontsize=5.5,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))
        ax.set_xticks([(i+1)+0.2 for i in range(len(labels))])
        ax.set_xticklabels([s.replace('151','') for s in labels], fontsize=8)
        ax.set_title(METRIC_TITLES[m], fontsize=11)
        if m == 'corr':
            ax.set_ylabel('Value', fontsize=9)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        if m == 'wasserstein':
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor=C_REAL, label='Real'), Patch(facecolor=C_SHUF, label='Shuffle')],
                      loc='upper right', fontsize=8, frameon=False)
    fig.suptitle('Block matrix fit per sample (Real vs Shuffle)', fontsize=12)
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.savefig(f'{OUT_DIR}/fig_B_supp_per_sample.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/fig_B_supp_per_sample.pdf', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  supplementary figure (box) saved: {OUT_DIR}/fig_B_supp_per_sample.png")

    # ---- Supplementary figure 2: bar-chart version (per-sample Real/Shuffle mean ± SEM + p-values) ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, m in zip(axes, ['corr','kl','wasserstein']):
        labels = list(samples_data.keys())
        real_means = [np.mean(samples_data[s]['real'][m]) for s in labels]
        shuf_means = [np.mean(samples_data[s]['shuf'][m]) for s in labels]
        real_sems = [np.std(samples_data[s]['real'][m])/np.sqrt(len(samples_data[s]['real'][m])) for s in labels]
        shuf_sems = [np.std(samples_data[s]['shuf'][m])/np.sqrt(len(samples_data[s]['shuf'][m])) for s in labels]
        pvals = []
        for s in labels:
            rv = np.array(samples_data[s]['real'][m]); sv = np.array(samples_data[s]['shuf'][m])
            alt = 'greater' if m == 'corr' else 'less'
            p = mannwhitneyu(rv, sv, alternative=alt)[1] if len(rv) >= 2 and len(sv) >= 2 else np.nan
            pvals.append(p)
        x = np.arange(len(labels))
        w = 0.35
        b1 = ax.bar(x - w/2, real_means, w, yerr=real_sems, label='Real', color=C_REAL, alpha=0.8,
                    capsize=3, edgecolor='white', linewidth=0.5)
        b2 = ax.bar(x + w/2, shuf_means, w, yerr=shuf_sems, label='Shuffle', color=C_SHUF, alpha=0.8,
                    capsize=3, edgecolor='white', linewidth=0.5)
        # p-value annotations (above each sample)
        ymax = max(max(real_means), max(shuf_means))
        for xi, pv in zip(x, pvals):
            if np.isnan(pv): continue
            pstr = f"P={pv:.1e}" if pv >= 0.001 else 'P<0.001'
            sig = '***' if pv<0.001 else ('**' if pv<0.01 else ('*' if pv<0.05 else 'ns'))
            ax.text(xi, ymax*1.05, pstr+f'\n{sig}', ha='center', fontsize=6, color='black')
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace('151','') for s in labels], fontsize=8)
        ax.set_title(METRIC_TITLES[m], fontsize=11)
        if m == 'corr':
            ax.set_ylabel('Value', fontsize=9)
        ax.axhline(0, color='black', linewidth=0.8)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        if m == 'wasserstein':
            ax.legend(fontsize=8, frameon=False)
    fig.suptitle('Block matrix fit per sample: mean ± SEM (Real vs Shuffle)', fontsize=12)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    fig.savefig(f'{OUT_DIR}/fig_B_supp_per_sample_bar.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/fig_B_supp_per_sample_bar.pdf', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  supplementary figure (bar) saved: {OUT_DIR}/fig_B_supp_per_sample_bar.png")
else:
    print("Panel B has no data; skipping main and supplementary figures")
