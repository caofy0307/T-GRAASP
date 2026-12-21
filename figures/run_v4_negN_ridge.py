"""Frontal lobe (151676) AB-BA cell-pair regression v2 (ridge + permutation test)."""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve, roc_auc_score

from scipy import stats
from scipy.special import expit
from scipy.linalg import cho_factor, cho_solve
from statsmodels.stats.multitest import multipletests
import gseapy as gp

warnings.filterwarnings("ignore")

# ============================================================
# 1) Configuration
# ============================================================

import argparse as _argparse
_ap = _argparse.ArgumentParser()
_ap.add_argument("--model", required=True, choices=["best_model_edge_noy_test_76","best_model_edge_y_MT_76","best_model_knn_noy_test","best_model_knn_y_run"])
_ap.add_argument("--pair", required=True, choices=["LR","PPI"])
_ap.add_argument("--N", type=int, required=True, help="neighbor threshold top N")
_ap.add_argument("--p_plot", type=float, default=0.05, help="p threshold for sig_pair plotting")
_ap.add_argument("--no_plot", action="store_true", help="skip the sig_pair figure (only output results/tables/volcano)")
_ap.add_argument("--no_enrich", action="store_true", help="skip enrichment (gseapy)")
_ap.add_argument("--n_perm", type=int, default=10000, help="number of permutations (PPI can use 1000 for speed)")
_a = _ap.parse_args()

# ---- model: one of the 4 upstream models (results saved in a directory per model name) ----
MODEL_NAME = _a.model
# ---- experiment: gene-pair type ----
PAIR_TYPE = _a.pair
N_NEIGHBORS = _a.N
PLOT_P_THRESHOLD_IN = _a.p_plot
SKIP_PLOT = _a.no_plot
SKIP_ENRICH = _a.no_enrich

# ---- dataset ----
SAMPLE_ID = "151676"
RAW_DIR = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw/"

# ---- intermediate variables (one set per model, produced by explainer_embedding_edge.py) ----
# intermediate variable directory: point explainer's ATTR_SAVE_DIR here per model (or set your own actual path)
INTERMEDIATE_DIR = ("/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/"
                    f"tmp/tmp_out/attribution_151676_{MODEL_NAME}")
NODE_Z_PATH = os.path.join(INTERMEDIATE_DIR, f"node_embedding_z_run1_epoch1.npy")
NODE_X_PATH = os.path.join(INTERMEDIATE_DIR, f"node_input_x_run1_epoch1.npy")
POS_EDGE_INDEX_PATH = os.path.join(INTERMEDIATE_DIR, f"pos_edge_index_run1_epoch1.npy")
# edge attribution (used for node-attribution aggregation -> PCA -> G selection in the first Ridge)
EDGE_ATTR_PATH = os.path.join(INTERMEDIATE_DIR, f"edge_z_attr_gradabs_run1_epoch1.npy")

# ---- raw data ----
TRUTH_PATH = f"{RAW_DIR}151676_truth.txt"          # barcode, layer (0~6)
POSITION_PATH = f"{RAW_DIR}151676_position.txt"    # V1..V6; V5/V6 are the coordinates

# ---- genes / LR / PPI ----
GENE_ANNO_PATH = ("/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/"
                  "tmp/context_ppi/gene_symbol_id_mapping.csv")   # 1869 genes
LR_FILE = ("/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/"
           "tmp/PPI_LR_corr/PPI_LR.txt")                          # V4=ligand, V5=receptor
PPI_FILE = ("/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/PPI/"
            "PPI.connect1_400.txt")                               # last two columns = gene pair

# ---- regression / inference ----
INFERENCE_MODE = "ridge_perm"   # "ridge_perm" or "ols_analytic"
RIDGE_ALPHA = 10.0
N_PERMUTATIONS = _a.n_perm
NEG_POS_RATIO = 10              # negative samples = positive edges × 10
RANDOM_SEED = 42
REGRESS_Y = "score"             # "score": y = continuous sigmoid score;  "binary": y = 0/1

# ---- PCA / G ----
TOP_PCS = 3
TOP_K_FOR_PAIR = 500            # take the top500 genes per PC, merge and deduplicate to get G

# ---- significance ----
P_VALUE_THRESHOLD = 0.05
USE_FDR_CORRECTION = True
FDR_THRESHOLD = 0.05

# ---- enrichment ----
EDGE_STRATEGY = "GradAbs"
TOP_GENES_FOR_ENRICH = 500
TOP_TERMS = 10

# ---- visualization ----
MAX_DRAW_EDGES = 30000
EDGE_ALPHA = 0.40
POINT_ALPHA = 0.70            # boundary-cell point opacity (lower = more transparent; 0.7 = more opaque)
COLOR_EPS = 1e-10
COLOR_GAMMA = 0.25
PLOT_SIG_PAIRS = not SKIP_PLOT
PLOT_P_THRESHOLD = PLOT_P_THRESHOLD_IN  # specified on the command line (default p<0.05, can switch to p<0.1)

# ---- output directory: model name/{PAIR_TYPE} (separate subdirs for LR and PPI, no conflict) ----
OUT_ROOT = ("/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/"
            "tmp/tmp_out/前额叶_v2")
OUTDIR_MODEL = os.path.join(OUT_ROOT, MODEL_NAME, f"{PAIR_TYPE}_ridge_v4_{N_NEIGHBORS}")
os.makedirs(OUTDIR_MODEL, exist_ok=True)
print(f"model: {MODEL_NAME}")
print(f"output directory: {OUTDIR_MODEL}")

# ============================================================
# 2) Utility functions
# ============================================================

def check_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"file not found: {path}")


def clean_colname(col):
    return str(col).strip().strip('"').strip("'")


def aggregate_edge_attr_to_nodes(edge_attr, pos_edge_index, n_nodes):
    u = pos_edge_index[0].astype(np.int64)
    v = pos_edge_index[1].astype(np.int64)
    node_sum = np.zeros((n_nodes, edge_attr.shape[1]), dtype=np.float64)
    node_degree = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(node_sum, u, edge_attr)
    np.add.at(node_sum, v, edge_attr)
    np.add.at(node_degree, u, 1.0)
    np.add.at(node_degree, v, 1.0)
    return node_sum / np.maximum(node_degree[:, None], 1.0)


def symmetric_dedup(pairs_df):
    """Symmetric dedup: treat AB and BA as the same pair, using canonical order (sorted by gene symbol)."""
    df = pairs_df.copy()
    key = df.apply(
        lambda r: "||".join(sorted([str(r["gene_A"]).upper(), str(r["gene_B"]).upper()])),
        axis=1,
    )
    df["_key"] = key
    df = df.drop_duplicates(subset="_key", keep="first").drop(columns="_key").reset_index(drop=True)
    return df


def load_gene_pairs(pair_type):
    """Load gene pairs and [symmetrically deduplicate] them.
    LR:  PPI_LR.txt (V4=ligand, V5=receptor)
    PPI: PPI.connect1_400.txt (last two columns = gene pair)
    Returns columns: gene_A, gene_B, source
    """
    if pair_type == "LR":
        lr = pd.read_csv(LR_FILE, sep=r"\s+", engine="python")
        lr.columns = [clean_colname(c) for c in lr.columns]
        pairs = lr[["V4", "V5"]].copy()
        pairs.columns = ["gene_A", "gene_B"]
        pairs["source"] = "LR"
    elif pair_type == "PPI":
        ppi = pd.read_csv(PPI_FILE, header=None, sep=r"\s+")
        print(f"PPI file column count: {ppi.shape[1]}")
        if ppi.shape[1] >= 2:
            pairs = ppi.iloc[:, -2:].copy()
        else:
            raise ValueError(f"PPI file has too few columns: {ppi.shape[1]} columns, need at least 2")
        pairs.columns = ["gene_A", "gene_B"]
        pairs["source"] = "PPI"
    elif pair_type == "LR_PPI":
        lr = pd.read_csv(LR_FILE, sep=r"\s+", engine="python")
        lr.columns = [clean_colname(c) for c in lr.columns]
        lr_pairs = lr[["V4", "V5"]].copy()
        lr_pairs.columns = ["gene_A", "gene_B"]
        lr_pairs["source"] = "LR"
        ppi = pd.read_csv(PPI_FILE, header=None, sep=r"\s+")
        if ppi.shape[1] >= 2:
            ppi_pairs = ppi.iloc[:, -2:].copy()
        else:
            raise ValueError(f"PPI file has too few columns: {ppi.shape[1]} columns, need at least 2")
        ppi_pairs.columns = ["gene_A", "gene_B"]
        ppi_pairs["source"] = "PPI"
        pairs = pd.concat([lr_pairs, ppi_pairs], ignore_index=True)
    else:
        raise ValueError(f"Unknown pair_type: {pair_type}")

    for col in ["gene_A", "gene_B"]:
        pairs[col] = pairs[col].astype(str).str.strip().str.strip('"').str.strip("'").str.upper()
    pairs = pairs[
        (pairs["gene_A"] != "") & (pairs["gene_B"] != "") &
        (pairs["gene_A"] != "NAN") & (pairs["gene_B"] != "NAN")
    ]
    pairs = symmetric_dedup(pairs)
    print(f"loaded {pair_type} gene pairs (after symmetric dedup): {len(pairs)}")
    if pair_type == "LR_PPI":
        print(f"  of which LR: {pairs[pairs['source']=='LR'].shape[0]} pairs")
        print(f"  of which PPI: {pairs[pairs['source']=='PPI'].shape[0]} pairs")
    return pairs


def ridge_permutation_test_fast(X_std, y, alpha=10.0, n_permutations=1000, seed=0):
    """Ridge + permutation test (fast version): precompute XtX once; each permutation only recomputes Xt·y_perm.
    p value = (number of exceedances + 1) / (number of permutations + 1) (Monte Carlo; min p = 1/(n_perm+1))."""
    n, F = X_std.shape
    yc = y - y.mean()
    XtX = X_std.T @ X_std
    A = XtX + alpha * np.eye(F)
    cA, low = cho_factor(A)

    b_real = cho_solve((cA, low), X_std.T @ yc)
    y_pred = X_std @ b_real
    ss_tot = np.dot(yc, yc)
    ss_res = np.dot(yc - y_pred, yc - y_pred)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    rng = np.random.default_rng(seed)
    perm_coefs = np.zeros((n_permutations, F), dtype=np.float32)
    Xt = X_std.T
    for i in range(n_permutations):
        yp = yc[rng.permutation(n)]
        perm_coefs[i] = cho_solve((cA, low), Xt @ yp)

    p_values = (np.sum(np.abs(perm_coefs) >= np.abs(b_real), axis=0) + 1.0) / (n_permutations + 1.0)
    return b_real, p_values, r_squared


def ols_analytic_pvalues(X_std, y):
    """OLS analytic p values (t-test, df=n-F).
    Use np.linalg.solve for the XtX inverse (much faster than pinv's SVD; works for PPI with 9000 features); fall back to pinv on failure."""
    n, F = X_std.shape
    yc = y - y.mean()
    XtX = X_std.T @ X_std
    Xty = X_std.T @ yc
    try:
        b_real = np.linalg.solve(XtX, Xty)
        XtX_inv = np.linalg.solve(XtX, np.eye(F))     # full inverse, for SE
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)
        b_real = XtX_inv @ Xty
    y_pred = X_std @ b_real
    rss = np.dot(yc - y_pred, yc - y_pred)
    ss_tot = np.dot(yc, yc)
    r_squared = 1 - rss / ss_tot if ss_tot > 0 else 0.0
    dof = max(n - F, 1)
    sigma2 = rss / dof
    se = np.sqrt(np.clip(np.diag(XtX_inv), 0, None) * sigma2)
    t_stat = b_real / np.maximum(se, 1e-12)
    p_values = 2.0 * stats.t.sf(np.abs(t_stat), df=dof)
    return b_real, p_values, r_squared


def compute_pos_edge_importance(z_pca, pos_edge_index, strategy="GradAbs"):
    u = pos_edge_index[0].astype(np.int64)
    v = pos_edge_index[1].astype(np.int64)
    zu = z_pca[u]; zv = z_pca[v]
    if strategy == "GradAbs":
        edge_attr = np.abs(zv) + np.abs(zu)
    elif strategy == "AbsGradInput":
        edge_attr = 2.0 * np.abs(zu * zv)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return edge_attr


def enrich_go_kegg_for_gene_list(gene_list, pc_name, outdir_base, top_terms=10, cutoff=0.05, organism="Human"):
    gene_list = sorted({g for g in gene_list if isinstance(g, str) and g.strip()})
    outdir = os.path.join(outdir_base, f"enrichment_{pc_name}")
    os.makedirs(outdir, exist_ok=True)
    if len(gene_list) < 3:
        return None
    try:
        enrich_res = gp.enrichr(
            gene_list=gene_list, organism=organism,
            gene_sets=["GO_Biological_Process_2021", "GO_Molecular_Function_2021",
                       "GO_Cellular_Component_2021", "KEGG_2021_Human"],
            outdir=outdir, cutoff=cutoff,
        )
        df = enrich_res.results
        if df is None or len(df) == 0:
            return None
        df = df.sort_values("Adjusted P-value", ascending=True).head(top_terms)
        return df
    except Exception as e:
        print(f"    enrichment analysis error: {e}")
        return None


LAYER_COLORS = {
    0: "#A8E890",   # WM
    1: "#EA047E",
    2: "#FF9A00",
    3: "#FCE38A",
    4: "red",
    5: "#00ADB5",
    6: "#775F56",
}

def scatter_cells_by_layer(ax, coords_pts, layer_vals, node_size=6, alpha=0.5):
    """Color cells by layer (custom colors, returns legend handles)."""
    uniq = np.unique(layer_vals)
    handles = []
    for lv in uniq:
        mask = layer_vals == lv
        _lab = "WM" if int(lv) == 0 else f"Layer{int(lv)}"   # L0->WM, the rest -> Layer{n}
        _col = LAYER_COLORS.get(int(lv), plt.cm.tab10(int(lv) % 10))
        h = ax.scatter(coords_pts[mask, 0], coords_pts[mask, 1],
                       s=node_size, c=[_col], alpha=alpha,
                       linewidths=0, label=_lab)
        handles.append(h)
    return handles


def plot_combined_pcs(pc_indices, outpath, title):
    n_pcs = len(pc_indices)
    n_cols = min(3, n_pcs)
    n_rows = (n_pcs + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(9 * n_cols, 8 * n_rows), dpi=200)
    if n_pcs == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    segs = np.stack([coords[plot_u_orig], coords[plot_v_orig]], axis=1)
    norm = plt.Normalize(vmin=GLOBAL_VMIN, vmax=GLOBAL_VMAX)
    cmap_obj = plt.cm.get_cmap("Greys")

    valid_coords_mask = ~np.isnan(coords[:, 0]) & ~np.isnan(coords[:, 1])
    analysis_mask = np.zeros(n_nodes, dtype=bool)
    analysis_mask[analysis_nodes] = True
    background_mask = valid_coords_mask & (~analysis_mask)

    x_min, x_max = np.nanmin(coords[valid_coords_mask, 0]), np.nanmax(coords[valid_coords_mask, 0])
    y_min, y_max = np.nanmin(coords[valid_coords_mask, 1]), np.nanmax(coords[valid_coords_mask, 1])
    x_span, y_span = max(x_max - x_min, 1.0), max(y_max - y_min, 1.0)
    x_pad, y_pad = x_span * 0.03, y_span * 0.03

    for i, pc_idx in enumerate(pc_indices):
        ax = axes[i]
        values = pc_w_all[pc_idx, plot_edge_mask]
        lc = LineCollection(segs, colors=cmap_obj(norm(values)), linewidths=1.2, alpha=0.85)
        ax.add_collection(lc)
        ax.scatter(coords[background_mask, 0], coords[background_mask, 1], s=3, c="lightgray", alpha=0.15)
        # [changed] color boundary cells by layer (nodes enlarged 20%: s=5->6), and add a legend
        handles = scatter_cells_by_layer(ax, coords[analysis_nodes],
                                         node_labels[analysis_nodes], node_size=14, alpha=POINT_ALPHA)
        ax.legend(handles=handles, fontsize=8, loc="best", framealpha=0.6)
        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
        ax.set_title(f"PC{pc_idx}", fontsize=12)

    for j in range(n_pcs, len(axes)):
        axes[j].axis("off")

    fig.subplots_adjust(left=0.03, right=0.88, bottom=0.05, top=0.90, wspace=0.05, hspace=0.10)
    cbar_ax = fig.add_axes([0.91, 0.18, 0.018, 0.64])
    sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Edge importance", fontsize=10)
    fig.suptitle(title, fontsize=14)

    fig.savefig(outpath, bbox_inches="tight", dpi=200)
    pdf_path = os.path.splitext(outpath)[0] + ".pdf"
    fig.savefig(pdf_path, bbox_inches="tight", format="pdf")
    plt.close(fig)
    print(f"  saved: {outpath}, {pdf_path}")


# ============================================================
# 3) Load intermediate variables + 151676 raw data
# ============================================================

print("=" * 60)
print("loading intermediate variables and 151676 data...")
print("=" * 60)

for p in [NODE_Z_PATH, NODE_X_PATH, POS_EDGE_INDEX_PATH, EDGE_ATTR_PATH,
          TRUTH_PATH, POSITION_PATH, GENE_ANNO_PATH]:
    check_file(p)

x = np.load(NODE_X_PATH).astype(np.float64)          # [3431, 1869]
z = np.load(NODE_Z_PATH).astype(np.float64)          # [3431, 16]
pos_edge_index = np.load(POS_EDGE_INDEX_PATH)        # [2, E]
edge_attr_original = np.load(EDGE_ATTR_PATH)         # [E, 16]

n_nodes, n_features = x.shape
n_edges = pos_edge_index.shape[1]
print(f"x: {x.shape}  z: {z.shape}  edge_index: {pos_edge_index.shape}  edge_attr: {edge_attr_original.shape}")

# [changed] log1p the input gene expression first, then normalize to [0,1]
_xmin0, _xmax0 = float(x.min()), float(x.max())
x = np.log1p(x)
_xmin1, _xmax1 = float(x.min()), float(x.max())
x = (x - _xmin1) / (_xmax1 - _xmin1 + 1e-12)
print(f"expression: before log1p [{_xmin0:.3f}, {_xmax0:.3f}] -> after log1p [{_xmin1:.3f}, {_xmax1:.3f}] -> normalized [0,1]")

# ---- 151676 truth (layer) + position (coordinates), aligned with the intermediate variables ----
truth = pd.read_csv(TRUTH_PATH, sep=" ", header=0, index_col=0)
truth.columns = [clean_colname(c) for c in truth.columns]
position = pd.read_csv(POSITION_PATH, sep=" ", header=0, index_col=0)

layer_raw = pd.to_numeric(truth["layer"], errors="coerce").to_numpy(dtype=float)
valid_mask = ~np.isnan(layer_raw)
print(f"valid cells (non-NaN layer): {valid_mask.sum()} / {len(layer_raw)}")

if valid_mask.sum() != n_nodes:
    print(f"warning: valid cell count {valid_mask.sum()} differs from the intermediate-variable node count {n_nodes}; will truncate to {n_nodes}")
    valid_mask = np.zeros(len(layer_raw), dtype=bool)
    valid_mask[:n_nodes] = True

node_labels = layer_raw[valid_mask].astype(float)   # used for boundary determination
coords = position.iloc[:, [4, 5]].to_numpy(dtype=float)[valid_mask]   # V5, V6 = X, Y
# [changed] coordinate transform: rotate 180° + swap x/y + rotate 180° again = equivalent to just swapping x/y: (x, y) -> (y, x)
coords = coords[:, [1, 0]]
print(f"layer unique values: {np.unique(node_labels)}")
print(f"coordinate range: X=[{coords[:,0].min():.0f},{coords[:,0].max():.0f}] Y=[{coords[:,1].min():.0f},{coords[:,1].max():.0f}]")

gene_anno = pd.read_csv(GENE_ANNO_PATH)
id2sym_arr = np.array([f"UNKNOWN_{i}" for i in range(n_features)], dtype=object)
for _, row in gene_anno.iterrows():
    gid = int(row["gene_id"])
    if 0 <= gid < n_features:
        sym = str(row["gene_symbol"]).strip()
        if sym and sym.lower() != "nan":
            id2sym_arr[gid] = sym

# ============================================================
# 4) Boundary filtering (graph edges with different layers -> boundary edges -> boundary nodes)
# ============================================================

u = pos_edge_index[0].astype(np.int64)
v = pos_edge_index[1].astype(np.int64)

boundary_edge_mask = node_labels[u] != node_labels[v]
boundary_u = u[boundary_edge_mask]
boundary_v = v[boundary_edge_mask]
boundary_nodes = np.unique(np.concatenate([boundary_u, boundary_v])) if boundary_edge_mask.sum() > 0 else np.array([], dtype=int)

print(f"total nodes: {n_nodes}  total edges: {n_edges}")
print(f"boundary edges: {boundary_edge_mask.sum()}  boundary nodes: {len(boundary_nodes)}")

analysis_name = "boundary"
analysis_nodes = boundary_nodes
plot_edge_mask = boundary_edge_mask
plot_u_orig = u[plot_edge_mask]
plot_v_orig = v[plot_edge_mask]
node_to_local = {node: idx for idx, node in enumerate(analysis_nodes)}
print(f"analysis node count: {len(analysis_nodes)}  plotted edge count: {plot_edge_mask.sum()}")

# ============================================================
# 5) PCA(z) + first Ridge
#    [changed] PCA input = node embedding z (consistent with reference cell35), not node_attr
# ============================================================

pca = PCA(n_components=0.90, random_state=0)
z_pca_analysis = pca.fit_transform(z[analysis_nodes])
k = z_pca_analysis.shape[1]
z_pca_full = np.zeros((n_nodes, k), dtype=np.float64)
z_pca_full[analysis_nodes] = z_pca_analysis
print(f"PCA retained PC count: {k}  cumulative explained variance: {pca.explained_variance_ratio_.sum():.4f}")

x_for_reg = x[analysis_nodes]
z_for_reg = z_pca_full[analysis_nodes]
model = make_pipeline(StandardScaler(with_mean=True, with_std=True),
                      Ridge(alpha=RIDGE_ALPHA, random_state=0))
model.fit(x_for_reg, z_for_reg)
coef = model.named_steps["ridge"].coef_
if coef.ndim == 1:
    coef = coef[np.newaxis, :]
print(f"first Ridge coefficient shape: {coef.shape}")

# ---------------- edge importance (used for the per-PC / combined plots) ----------------
edge_attr_pca = compute_pos_edge_importance(z_pca_full, pos_edge_index, strategy=EDGE_STRATEGY)
np.save(os.path.join(OUTDIR_MODEL,
                     f"{SAMPLE_ID}_edge_z_attr_{analysis_name}_{EDGE_STRATEGY}.npy"), edge_attr_pca)
print(f"edge importance shape: {edge_attr_pca.shape}")

# ============================================================
# 6) Merge the top500 genes of the top3 PCs -> deduplicated gene set G
# ============================================================

print(f"\nmerging the top{TOP_K_FOR_PAIR} genes of the top{min(k, TOP_PCS)} PCs -> G")
G = set()
gene_to_pcs = {}   # gene_id -> set(PC indices it belongs to)
for pc_idx in range(min(k, TOP_PCS)):
    pc_coef_all = coef[pc_idx]
    gene_ids = [gid for gid in range(n_features)
                if id2sym_arr[gid] is not None and not str(id2sym_arr[gid]).startswith("UNKNOWN")]
    gene_ids.sort(key=lambda gid: abs(pc_coef_all[gid]), reverse=True)
    top_ids = gene_ids[:TOP_K_FOR_PAIR]
    G.update(top_ids)
    for gid in top_ids:
        gene_to_pcs.setdefault(gid, set()).add(pc_idx)
    print(f"  PC{pc_idx}: top{min(TOP_K_FOR_PAIR,len(gene_ids))} genes")
print(f"gene set G size after merge and dedup: {len(G)}")
_g_df = pd.DataFrame({"gene_id": sorted(G), "gene_symbol": [id2sym_arr[g] for g in sorted(G)]})
# [new] which PCs each gene belongs to (can belong to multiple)
_g_df["PCs"] = [",".join(f"PC{p}" for p in sorted(gene_to_pcs[g])) for g in _g_df["gene_id"]]
for _pc in range(min(k, TOP_PCS)):
    _g_df[f"PC{_pc}"] = _g_df["gene_id"].apply(lambda g: int(_pc in gene_to_pcs.get(g, set())))
_g_df.to_csv(os.path.join(OUTDIR_MODEL, f"{SAMPLE_ID}_merged_G_top{TOP_K_FOR_PAIR}x{min(k, TOP_PCS)}.csv"), index=False)
print(f"saved G×PC table: {OUTDIR_MODEL}/151676_merged_G_top{TOP_K_FOR_PAIR}x{min(k, TOP_PCS)}.csv")

# ============================================================
# 7) Gene pairs: symmetric dedup + intersect with G
# ============================================================

print(f"\nloading gene pairs (type: {PAIR_TYPE}), intersecting with G after symmetric dedup...")
gene_pairs = load_gene_pairs(PAIR_TYPE)

gene_symbol_to_id = {}
for idx in range(n_features):
    sym = id2sym_arr[idx]
    if sym is not None and not str(sym).startswith("UNKNOWN"):
        gene_symbol_to_id[sym] = idx

valid_pairs = []
for _, row in gene_pairs.iterrows():
    gene_A = row["gene_A"]; gene_B = row["gene_B"]; source = row.get("source", "UNKNOWN")
    gA_id = gene_symbol_to_id.get(gene_A)
    gB_id = gene_symbol_to_id.get(gene_B)
    if (gA_id is not None) and (gB_id is not None) and (gA_id in G) and (gB_id in G):
        valid_pairs.append({"gene_A": gene_A, "gene_B": gene_B,
                            "gene_A_id": int(gA_id), "gene_B_id": int(gB_id), "source": source})
print(f"gene pair count after intersecting with G: {len(valid_pairs)}")
if PAIR_TYPE == "LR_PPI":
    vdf = pd.DataFrame(valid_pairs)
    print(f"  of which LR: {vdf[vdf['source']=='LR'].shape[0]} pairs  of which PPI: {vdf[vdf['source']=='PPI'].shape[0]} pairs")
if len(valid_pairs) == 0:
    raise ValueError("no gene pairs intersect with G; cannot run regression.")

# [new] pair×PC table: which PCs the two genes of each pair belong to
_pair_rows = []
for pr in valid_pairs:
    ga = pr["gene_A"]; gb = pr["gene_B"]
    gaid = pr["gene_A_id"]; gbid = pr["gene_B_id"]
    _pair_rows.append({
        "gene_A": ga, "gene_B": gb,
        "gene_A_PCs": ",".join(f"PC{p}" for p in sorted(gene_to_pcs.get(gaid, []))) or "none",
        "gene_B_PCs": ",".join(f"PC{p}" for p in sorted(gene_to_pcs.get(gbid, []))) or "none",
        "gene_A_inPC0": int(0 in gene_to_pcs.get(gaid, set())),
        "gene_A_inPC1": int(1 in gene_to_pcs.get(gaid, set())),
        "gene_A_inPC2": int(2 in gene_to_pcs.get(gaid, set())),
        "gene_B_inPC0": int(0 in gene_to_pcs.get(gbid, set())),
        "gene_B_inPC1": int(1 in gene_to_pcs.get(gbid, set())),
        "gene_B_inPC2": int(2 in gene_to_pcs.get(gbid, set())),
    })
pd.DataFrame(_pair_rows).to_csv(os.path.join(OUTDIR_MODEL, f"{SAMPLE_ID}_cellpair_{PAIR_TYPE}_genePC.csv"), index=False)
print(f"saved pair×PC table: {SAMPLE_ID}_cellpair_{PAIR_TYPE}_genePC.csv")

# ============================================================
# 8) Optimal ROC threshold + nearest-neighbor negative sampling
#     positive samples = boundary edges (cross-layer); negative samples = for each boundary cell, the top-N nearest neighbors among the other boundary cells, minus all graph edges, then randomly sample 10×
print(f"\npositive samples: boundary edges; negative samples: top-{N_NEIGHBORS} neighbors (minus all graph edges) ×{NEG_POS_RATIO}")
from scipy.spatial import cKDTree
z_all = z
n_b = len(analysis_nodes)
rng = np.random.default_rng(RANDOM_SEED)

pos_e_u = u[boundary_edge_mask].astype(np.int64)
pos_e_v = v[boundary_edge_mask].astype(np.int64)
n_pos = len(pos_e_u)
scores_pos = expit(np.sum(z_all[pos_e_u] * z_all[pos_e_v], axis=1))
print(f"positive (boundary) edge count: {n_pos}  score range: [{scores_pos.min():.4f}, {scores_pos.max():.4f}]")

# all graph edges (directed, deduped to an undirected set), used for removal
_all_edge_set = set()
for _ea, _eb in zip(u.tolist(), v.tolist()):
    _all_edge_set.add((int(_ea), int(_eb)) if int(_ea) < int(_eb) else (int(_eb), int(_ea)))
b_global = analysis_nodes                    # boundary nodes (global id)
_b_idx = {int(g): i for i, g in enumerate(b_global)}
_b_coord = coords[b_global]                  # boundary cell coordinates
_b_tree = cKDTree(_b_coord)
_k = min(N_NEIGHBORS, n_b - 1)
_, _nn_idx = _b_tree.query(_b_coord, k=_k + 1)   # index 0 is self

# candidate negative samples: top-N neighbors per boundary cell (excluding self), minus all graph edges
_cand = set()
for _i in range(n_b):
    for _j in _nn_idx[_i][1:]:
        _gi = int(b_global[_i]); _gj = int(b_global[_j])
        _key = (_gi, _gj) if _gi < _gj else (_gj, _gi)
        if _key in _all_edge_set:
            continue
        _cand.add(_key)
_cand = sorted(_cand)
print(f"  top-{N_NEIGHBORS} candidate negative samples (minus all graph edges): {len(_cand)}")

n_neg_target = n_pos * NEG_POS_RATIO
if len(_cand) < n_neg_target:
    print(f"  not enough candidates ({len(_cand)}<{n_neg_target}), sampling with replacement")
    _sel = rng.choice(len(_cand), size=n_neg_target, replace=True)
else:
    _sel = rng.choice(len(_cand), size=n_neg_target, replace=False)
neg_u_g = np.array([_cand[i][0] for i in _sel], dtype=np.int64)
neg_v_g = np.array([_cand[i][1] for i in _sel], dtype=np.int64)
scores_neg = expit(np.sum(z_all[neg_u_g] * z_all[neg_v_g], axis=1))
print(f"negative sample (neighbor non-edge) count: {len(scores_neg)}  score range: [{scores_neg.min():.4f}, {scores_neg.max():.4f}]")

y_roc = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])
s_roc = np.concatenate([scores_pos, scores_neg])
fpr, tpr, ths = roc_curve(y_roc, s_roc)
t_star = ths[np.argmax(tpr - fpr)]
auc_val = roc_auc_score(y_roc, s_roc)
print(f"AUC = {auc_val:.4f}   optimal ROC threshold t* = {t_star:.4f}")

# ============================================================
# 9) Regression samples = positive edges + negative samples; predicted edges = boundary edges with sigmoid > t*
# ============================================================

print("\nregression samples = positive edges (boundary edges) + negative samples (random non-edge pairs × NEG_POS_RATIO); predicted edges = boundary edges with sigmoid > t*")
pred_pos_mask = scores_pos > t_star
n_pred = int(pred_pos_mask.sum())
print(f"predicted edge count (boundary edges with sigmoid > t*): {n_pred} / {n_pos}")

pos_u_local = np.array([node_to_local[g] for g in pos_e_u], dtype=np.int64)
pos_v_local = np.array([node_to_local[g] for g in pos_e_v], dtype=np.int64)
neg_u_local = np.array([node_to_local[g] for g in neg_u_g], dtype=np.int64)
neg_v_local = np.array([node_to_local[g] for g in neg_v_g], dtype=np.int64)

u_arr = np.concatenate([pos_u_local, neg_u_local])
v_arr = np.concatenate([pos_v_local, neg_v_local])
y_bin = np.concatenate([np.ones(n_pos), np.zeros(len(neg_u_g))])
if REGRESS_Y == "score":
    y_reg = np.concatenate([scores_pos, scores_neg])
else:
    y_reg = y_bin
print(f"total regression samples: {len(u_arr)}  (positive edges {n_pos} + negative samples {len(neg_u_g)})  y mode: {REGRESS_Y}")

# ============================================================
# 10) Build the AB-BA feature matrix X
# ============================================================

print(f"\nbuilding AB-BA feature matrix X ({len(u_arr)} samples × {len(valid_pairs)} gene pairs)")
x_b = x[analysis_nodes]
F = len(valid_pairs)
X = np.zeros((len(u_arr), F), dtype=np.float32)
for f_i, pr in enumerate(valid_pairs):
    A = pr["gene_A_id"]; B = pr["gene_B_id"]
    X[:, f_i] = x_b[u_arr, A] * x_b[v_arr, B] + x_b[u_arr, B] * x_b[v_arr, A]

X_std_vals = np.std(X, axis=0)
const_cols = np.where(X_std_vals < 1e-12)[0]
if len(const_cols) > 0:
    print(f"  removed {len(const_cols)} constant gene pairs")
    valid_cols = np.where(X_std_vals >= 1e-12)[0]
    X = X[:, valid_cols]
    valid_pairs = [valid_pairs[i] for i in valid_cols]
print(f"valid gene pair count: {X.shape[1]}  X range: [{X.min():.6f}, {X.max():.6f}]")

scaler = StandardScaler(with_mean=True, with_std=True)
X_std = scaler.fit_transform(X)

# ============================================================
# 11) Regression + permutation test / OLS
# ============================================================

print(f"\ninference mode: {INFERENCE_MODE}")
if INFERENCE_MODE == "ridge_perm":
    print(f"Ridge regression (alpha={RIDGE_ALPHA}) + {N_PERMUTATIONS} permutation tests")
else:
    print("OLS analytic p/q (t-test + BH-FDR)")

import time as _tm
_t0 = _tm.perf_counter()
if INFERENCE_MODE == "ridge_perm":
    coef_pairs, p_values, r_squared = ridge_permutation_test_fast(
        X_std, y_reg, alpha=RIDGE_ALPHA, n_permutations=N_PERMUTATIONS, seed=RANDOM_SEED)
elif INFERENCE_MODE == "ols_analytic":
    coef_pairs, p_values, r_squared = ols_analytic_pvalues(X_std, y_reg)
else:
    raise ValueError(f"unknown INFERENCE_MODE: {INFERENCE_MODE}")
_run_time = _tm.perf_counter() - _t0
print(f"R² = {r_squared:.4f}")
if INFERENCE_MODE == "ridge_perm":
    print(f"[TIMING] {N_PERMUTATIONS} permutations took: {_run_time:.1f}s")

# ============================================================
# 12) Assemble results + FDR(q) + save
# ============================================================

results = []
for i, pr in enumerate(valid_pairs):
    results.append({
        "gene_A": pr["gene_A"], "gene_B": pr["gene_B"],
        "gene_A_id": pr["gene_A_id"], "gene_B_id": pr["gene_B_id"],
        "source": pr.get("source", "UNKNOWN"),
        "coef": coef_pairs[i], "abs_coef": np.abs(coef_pairs[i]),
        "p_value": p_values[i],
        "significant": p_values[i] < P_VALUE_THRESHOLD,
    })
res_df = pd.DataFrame(results)

if USE_FDR_CORRECTION:
    valid_p = res_df["p_value"].fillna(1.0).values
    _, p_adj, _, _ = multipletests(valid_p, method="fdr_bh")
    res_df["fdr_p_value"] = p_adj
    res_df["significant_fdr"] = p_adj < FDR_THRESHOLD

res_df = res_df.sort_values("p_value").reset_index(drop=True)
n_sig = res_df["significant"].sum()
n_sig_fdr = res_df["significant_fdr"].sum() if USE_FDR_CORRECTION else 0
print(f"significant gene pair count (p<{P_VALUE_THRESHOLD}): {n_sig}")
if USE_FDR_CORRECTION:
    print(f"significant gene pair count (q=FDR<{FDR_THRESHOLD}): {n_sig_fdr}")

# write all ABBA significance to one CSV (with coef/p/q/significant)
res_df.to_csv(os.path.join(OUTDIR_MODEL,
                           f"{SAMPLE_ID}_cellpair_ABBA_{PAIR_TYPE}_results.csv"), index=False)
if n_sig > 0:
    res_df[res_df["significant"]].to_csv(
        os.path.join(OUTDIR_MODEL,
                     f"{SAMPLE_ID}_cellpair_ABBA_significant_p{P_VALUE_THRESHOLD}.csv"), index=False)
# [changed] write the p<0.01 significant ones to a separate CSV
res_df[res_df["p_value"] < 0.01].to_csv(
    os.path.join(OUTDIR_MODEL, f"{SAMPLE_ID}_cellpair_ABBA_significant_p0.01.csv"), index=False)
y_scores = np.concatenate([scores_pos, scores_neg])
pd.DataFrame({"u_local": u_arr, "v_local": v_arr, "y_binary": y_bin,
              "sigmoid_score": y_scores}).to_csv(
    os.path.join(OUTDIR_MODEL, f"{SAMPLE_ID}_cellpair_ABBA_samples.csv"), index=False)

print(f"\nTop 10 gene pairs:")
print(res_df[["gene_A", "gene_B", "coef", "abs_coef", "p_value"]].head(10).to_string(index=False))

# ---- result summary plot (coef vs -log10 p) ----
_fig, _ax = plt.subplots(figsize=(8, 6), dpi=150)
_vx = res_df["coef"].values
_vy = -np.log10(np.clip(res_df["p_value"].values, 1e-300, None))
_vcolors = []
for _, _r in res_df.iterrows():
    if _r.get("significant_fdr", False):
        _vcolors.append("red")
    elif _r["significant"]:
        _vcolors.append("orange")
    else:
        _vcolors.append("gray")
_ax.scatter(_vx, _vy, c=_vcolors, s=20, alpha=0.7)
_ax.axhline(-np.log10(P_VALUE_THRESHOLD), ls="--", c="gray", lw=1)
_ax.set_xlabel("coef"); _ax.set_ylabel("-log10(p)")
_ax.set_title(f"{SAMPLE_ID} {MODEL_NAME} | {PAIR_TYPE} | volcano (red=q<{FDR_THRESHOLD})")
_fig.tight_layout()
_vol_path = os.path.join(OUTDIR_MODEL,
                         f"{SAMPLE_ID}_cellpair_ABBA_volcano_{PAIR_TYPE}_{INFERENCE_MODE}.png")
_fig.savefig(_vol_path, bbox_inches="tight", dpi=150)
plt.close(_fig)
print(f"  saved: {_vol_path}")

# ============================================================
# 13) Plot spatial coloring of gene pairs with p<threshold  [two versions]
#     v1: all-graph positive edges grayscale by |β|·W + nodes colored by layer + legend
#     v2: all-graph positive edges grayscale by |β|·W (same as v1) + nodes uncolored + no legend
#     colorbar: no normalization; directly show the actual log10(|β|·W+ε) values
# ============================================================

plot_pairs = res_df[res_df["p_value"] < PLOT_P_THRESHOLD].copy()
plot_threshold_desc = f"p<{PLOT_P_THRESHOLD}"
n_plot = len(plot_pairs)

def _gray_cbar_F(ax, cmin_p, cmax_p):
    """F-form colorbar: actual log10(|β|·W) values on W>0 edges."""
    sm = plt.cm.ScalarMappable(cmap=plt.cm.Greys, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.8, pad=0.02)
    if cmax_p > cmin_p:
        tv = np.linspace(cmin_p, cmax_p, 5)
        cbar.set_ticks((tv - cmin_p) / (cmax_p - cmin_p))
        cbar.set_ticklabels([f"{v:.2f}" for v in tv])
    else:
        cbar.set_ticks([])
    cbar.set_label("log10(|β|·W), W>0 edges", fontsize=9)
    return cbar

if n_plot > 0 and PLOT_SIG_PAIRS:
    print(f"\nplotting {n_plot} significant gene pairs ({plot_threshold_desc}), two versions each...")

    # ---- all-graph positive edges: pos_edge_index connects all cells (u,v are global indices, 0..n_nodes-1) ----
    all_u = u.astype(np.int64)
    all_v = v.astype(np.int64)
    print(f"  all-graph positive edge count: {len(all_u)}  (all nodes {n_nodes})")
    segs_all = np.stack([coords[all_u], coords[all_v]], axis=1)

    valid_coords_mask = ~np.isnan(coords[:, 0]) & ~np.isnan(coords[:, 1])
    x_min, x_max = np.nanmin(coords[valid_coords_mask, 0]), np.nanmax(coords[valid_coords_mask, 0])
    y_min, y_max = np.nanmin(coords[valid_coords_mask, 1]), np.nanmax(coords[valid_coords_mask, 1])
    x_span, y_span = max(x_max - x_min, 1.0), max(y_max - y_min, 1.0)
    x_pad, y_pad = x_span * 0.03, y_span * 0.03

    for _, row in plot_pairs.iterrows():
        gene_A, gene_B = row["gene_A"], row["gene_B"]
        A, B = int(row["gene_A_id"]), int(row["gene_B_id"])
        beta = row["coef"]

        # this gene pair's AB-BA predicted contribution |β|·W over all-graph positive edges (F-form: W>0 independent log10 normalization)
        W_all = x[all_u, A] * x[all_v, B] + x[all_u, B] * x[all_v, A]
        Wabs = np.abs(beta) * np.abs(W_all)
        mask_pos = Wabs > 0
        if mask_pos.sum() > 0:
            cv_pos = np.log10(Wabs[mask_pos])
            cmin_p, cmax_p = float(cv_pos.min()), float(cv_pos.max())
            cn_pos = np.full(len(W_all), 0.90)          # W=0 -> light gray background
            cn_pos[mask_pos] = (cv_pos - cmin_p) / (cmax_p - cmin_p + 1e-12)
        else:
            cn_pos = np.full(len(W_all), 0.90)
            cmin_p, cmax_p = 0.0, 1.0

        sig_label = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 else "*"
        q_str = f', q={row["fdr_p_value"]:.2e}' if USE_FDR_CORRECTION else ""
        title_txt = f'{gene_A}-{gene_B}\nβ={beta:.4f}, p={row["p_value"]:.2e}{q_str} {sig_label}'

        # ---------- version 1: nodes colored by layer + legend, edges F-colored ----------
        fig, ax = plt.subplots(figsize=(9, 8), dpi=200)
        # W=0 edges: very light gray thin lines
        if (~mask_pos).sum() > 0:
            ax.add_collection(LineCollection(segs_all[~mask_pos], colors="0.90",
                                             linewidths=0.4, alpha=0.35))
        # W>0 edges: F-normalized Greys
        if mask_pos.sum() > 0:
            ax.add_collection(LineCollection(segs_all[mask_pos],
                                             colors=plt.cm.Greys(cn_pos[mask_pos]),
                                             linewidths=1.0, alpha=0.8))
        handles = scatter_cells_by_layer(ax, coords, node_labels, node_size=6, alpha=POINT_ALPHA)
        ax.legend(handles=handles, fontsize=8, loc="best", framealpha=0.6)
        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xlabel("imagecol (X)", fontsize=9)
        ax.set_ylabel("imagerow (Y)", fontsize=9)
        _gray_cbar_F(ax, cmin_p, cmax_p)
        ax.set_title(f"v1  {title_txt}", fontsize=10)
        out_v1 = os.path.join(OUTDIR_MODEL,
                              f"{SAMPLE_ID}_sig_pair_{gene_A}_{gene_B}_{PAIR_TYPE}.png")
        plt.tight_layout()
        fig.savefig(out_v1, bbox_inches="tight", dpi=200)
        fig.savefig(os.path.splitext(out_v1)[0] + ".pdf", bbox_inches="tight", format="pdf")
        plt.close(fig)
        print(f"  saved(v1): {out_v1}")

        # ---------- version 2: nodes uncolored + no legend, edges F-colored ----------
        fig, ax = plt.subplots(figsize=(9, 8), dpi=200)
        if (~mask_pos).sum() > 0:
            ax.add_collection(LineCollection(segs_all[~mask_pos], colors="0.90",
                                             linewidths=0.4, alpha=0.35))
        if mask_pos.sum() > 0:
            ax.add_collection(LineCollection(segs_all[mask_pos],
                                             colors=plt.cm.Greys(cn_pos[mask_pos]),
                                             linewidths=1.0, alpha=0.8))
        ax.scatter(coords[valid_coords_mask, 0], coords[valid_coords_mask, 1],
                   s=4, c="gray", alpha=0.35, linewidths=0)
        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xlabel("imagecol (X)", fontsize=9)
        ax.set_ylabel("imagerow (Y)", fontsize=9)
        _gray_cbar_F(ax, cmin_p, cmax_p)
        ax.set_title(f"v2  {title_txt}", fontsize=10)
        out_v2 = os.path.join(OUTDIR_MODEL,
                              f"{SAMPLE_ID}_sig_pair_{gene_A}_{gene_B}_{PAIR_TYPE}_v2.png")
        plt.tight_layout()
        fig.savefig(out_v2, bbox_inches="tight", dpi=200)
        fig.savefig(os.path.splitext(out_v2)[0] + ".pdf", bbox_inches="tight", format="pdf")
        plt.close(fig)
        print(f"  saved(v2): {out_v2}")
else:
    print(f"\nno significant gene pairs with {plot_threshold_desc}, skipping plots")


# ============================================================
# 14) Enrichment analysis: run Enrichr GO/KEGG on the top genes of each PC
# ============================================================

if not SKIP_ENRICH:
    print(f"\nenrichment analysis (top {TOP_GENES_FOR_ENRICH} genes of each PC)")
    enrich_dir = os.path.join(OUTDIR_MODEL, 'enrichment_results')
    os.makedirs(enrich_dir, exist_ok=True)

    enrich_results = {}
    for pc_idx in range(min(k, TOP_PCS)):
        pc_name = f"PC{pc_idx}"
        print(f"\nprocessing {pc_name}...")
        pc_coef_all = coef[pc_idx]
        gene_info = []
        for gene_id in range(n_features):
            symbol = id2sym_arr[gene_id]
            if symbol is not None and not str(symbol).startswith("UNKNOWN"):
                gene_info.append({'gene': symbol, 'abs_coef': np.abs(pc_coef_all[gene_id])})
        sorted_genes = sorted(gene_info, key=lambda x: x['abs_coef'], reverse=True)
        top_genes = [g['gene'] for g in sorted_genes[:TOP_GENES_FOR_ENRICH]]
        print(f"  number of genes for enrichment analysis: {len(top_genes)}")
        if len(top_genes) < 3:
            continue
        pc_enrich_dir = os.path.join(enrich_dir, f"enrichment_{pc_name}")
        os.makedirs(pc_enrich_dir, exist_ok=True)
        pd.DataFrame({'gene': top_genes,
                      'abs_coef': [g['abs_coef'] for g in sorted_genes[:TOP_GENES_FOR_ENRICH]]}).to_csv(
            os.path.join(pc_enrich_dir, f"top{TOP_GENES_FOR_ENRICH}_genes.csv"), index=False)
        df = enrich_go_kegg_for_gene_list(gene_list=top_genes, pc_name=pc_name,
                                          outdir_base=enrich_dir, top_terms=TOP_TERMS,
                                          cutoff=0.05, organism="human")
        if df is not None and len(df) > 0:
            enrich_results[pc_name] = df
            print(f"  {pc_name} enrichment results (top 5):")
            print(df.head(5)[["Gene_set", "Term", "Adjusted P-value", "Overlap"]].to_string(index=False))
            df.to_csv(os.path.join(pc_enrich_dir, f"enrichr_summary_{EDGE_STRATEGY}.csv"), index=False)
        else:
            print(f"  {pc_name}: no significant enrichment results")
else:
    print("skipping enrichment analysis (--no_enrich)")

# 15) Combined edge-importance plot for the three PCs
# ============================================================

print(f"\ngenerating combined edge-importance plot (top {TOP_PCS} PCs)...")
pc_w_all = edge_attr_pca.T
n_pcs_total = pc_w_all.shape[0]
top_pcs = min(TOP_PCS, n_pcs_total)
pc_w_plot = pc_w_all[:top_pcs, plot_edge_mask]

GLOBAL_VMIN = float(pc_w_plot.min())
GLOBAL_VMAX = float(pc_w_plot.max())
if GLOBAL_VMAX <= GLOBAL_VMIN:
    GLOBAL_VMAX = GLOBAL_VMIN + 1e-12

plot_combined_pcs(
    pc_indices=list(range(top_pcs)),
    outpath=os.path.join(OUTDIR_MODEL,
                         f"{SAMPLE_ID}_{analysis_name}_edges_all_{top_pcs}PCs_{EDGE_STRATEGY}.png"),
    title=f"{SAMPLE_ID} {MODEL_NAME} | {analysis_name}: Top {top_pcs} PCs edge importance"
)

# [new] additionally plot a top-2 PC combined plot (if PC count >= 2)
if top_pcs >= 2:
    GLOBAL_VMIN = float(pc_w_all[:2, plot_edge_mask].min())
    GLOBAL_VMAX = float(pc_w_all[:2, plot_edge_mask].max())
    if GLOBAL_VMAX <= GLOBAL_VMIN:
        GLOBAL_VMAX = GLOBAL_VMIN + 1e-12
    plot_combined_pcs(
        pc_indices=[0, 1],
        outpath=os.path.join(OUTDIR_MODEL,
                             f"{SAMPLE_ID}_{analysis_name}_edges_all_2PCs_{EDGE_STRATEGY}.png"),
        title=f"{SAMPLE_ID} {MODEL_NAME} | {analysis_name}: Top 2 PCs edge importance"
    )

# ============================================================
# 16) Final statistics
# ============================================================

print("\n" + "=" * 60)
print("final statistics:")
print("=" * 60)
print(f"  - model: {MODEL_NAME}")
print(f"  - gene pair type: {PAIR_TYPE}")
print(f"  - merged gene set G size: {len(G)}")
print(f"  - gene pairs intersecting with G: {len(valid_pairs)}")
print(f"  - boundary cell count: {n_b}")
print(f"  - positive (boundary) edge count: {n_pos}  negative sample count: {len(neg_u_g)}")
print(f"  - predicted edge count (sigmoid>t*): {n_pred}")
print(f"  - regression sample count: {len(u_arr)}")
print(f"  - optimal ROC threshold: {t_star:.4f}  AUC: {auc_val:.4f}")
print(f"  - inference mode: {INFERENCE_MODE}" + (f"  permutations: {N_PERMUTATIONS}" if INFERENCE_MODE == "ridge_perm" else "  (OLS analytic)"))
print(f"  - R²: {r_squared:.4f}")
print(f"  - significant gene pair count (p<{P_VALUE_THRESHOLD}): {n_sig}")
print(f"output directory: {OUTDIR_MODEL}")
print("=" * 60)
