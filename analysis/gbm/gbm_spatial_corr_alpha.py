# -*- coding: utf-8 -*-
"""GBM P0-P4: spatial corr (corr_gbm) after linear R alignment with alpha shrinkage."""
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.neighbors import NearestNeighbors
from torch_geometric.utils import to_dense_adj

sys.path.insert(0, "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP")
from tgraasp import STx_encoder, STx_discriminator, STx_ARGVA, Alignment_Model  # noqa: E402
from tgraasp.utils import load_ppi_connectivity, compute_neighborhood_enrichment  # noqa: E402

BASE = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP"
D = os.path.join(BASE, "data")
CKPT = os.path.join(BASE, "checkpoints/final_pretrain_model_noy.pkl")
PPI = os.path.join(BASE, "data_spatial/gbm/PPI.connect1.txt")
LABEL = "integrated_snn_res.0.4"
DEVICE = "cuda:0"
SEED = 42
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
OUT = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/tmp_out/spatial_corr_alpha"
LAM = 1e-3


def clean(s):
    return str(s).strip().strip('"').replace(".", "-", 1)


def load_sp(sid):
    nodes = pd.read_csv(f"{D}/{sid}_hvg_sp_data.txt", sep=r"\s+", engine="python",
                        header=0, index_col=0)
    nodes.columns = [clean(c) for c in nodes.columns]
    nodes.index = [clean(i) for i in nodes.index]
    meta = pd.read_csv(f"{D}/{sid}_meta_sp.txt", sep=r"\s+", engine="python",
                       header=0, index_col=0)
    meta.columns = [str(c).strip().strip('"') for c in meta.columns]
    meta.index = [clean(i) for i in meta.index]
    pos = pd.read_csv(f"{D}/{sid}_position_sp.txt", sep=r"\s+", engine="python",
                      header=0, index_col=0)
    pos.columns = [str(c).strip().strip('"') for c in pos.columns]
    pos.index = [clean(i) for i in pos.index]
    common = [b for b in nodes.columns if b in meta.index and b in pos.index]
    x = torch.tensor(nodes[common].values.T, dtype=torch.float32)
    lab = meta.loc[common, LABEL].astype(str).str.strip().str.strip('"')
    y = torch.tensor(pd.to_numeric(lab, errors="coerce").values, dtype=torch.long)
    coord = torch.tensor(pos.loc[common, ["row", "col"]].values, dtype=torch.float32)
    return x, y, coord


def load_sc(sid):
    nodes = pd.read_csv(f"{D}/{sid}_hvg_data.txt", sep=r"\s+", engine="python",
                        header=0, index_col=0)
    nodes.columns = [clean(c) for c in nodes.columns]
    nodes.index = [clean(i) for i in nodes.index]
    meta = pd.read_csv(f"{D}/{sid}_meta.txt", sep=r"\s+", engine="python",
                       header=0, index_col=0)
    meta.columns = [str(c).strip().strip('"') for c in meta.columns]
    meta.index = [clean(i) for i in meta.index]
    common = [b for b in nodes.columns if b in meta.index]
    x = torch.tensor(nodes[common].values.T, dtype=torch.float32)
    lab = meta.loc[common, LABEL].astype(str).str.strip().str.strip('"')
    y = torch.tensor(pd.to_numeric(lab, errors="coerce").values, dtype=torch.long)
    return x, y


def build_edges_auto_radius(coord, k_max=50, target_degree=8, degree_tol=0.25, max_iter=15):
    xy = coord.detach().cpu().numpy()
    n = xy.shape[0]
    k_max = min(k_max, n - 1)
    nbrs = NearestNeighbors(n_neighbors=k_max + 1, metric="euclidean").fit(xy)
    dists, idx = nbrs.kneighbors(xy)
    dists, idx = dists[:, 1:], idx[:, 1:]
    d1_med = float(np.median(dists[:, 0])) or float(np.mean(dists[:, 0]))
    q = 2.0
    for _ in range(max_iter):
        r = q * d1_med; mask = dists <= r; deg = mask.sum(axis=1).mean()
        if deg < target_degree * (1 - degree_tol): q *= 1.2
        elif deg > target_degree * (1 + degree_tol): q /= 1.2
        else: break
    row = np.repeat(np.arange(n), k_max)[mask.reshape(-1)]
    col = idx.reshape(-1)[mask.reshape(-1)]
    ei = torch.tensor(np.vstack([row, col]), dtype=torch.long)
    ei = torch.cat([ei, ei[[1, 0], :]], dim=1)
    ei = torch.unique(ei, dim=1)
    return ei[:, ei[0] != ei[1]]


def build_model(m, conn, F):
    enc = STx_encoder(in_channels=F, hidden_channels=96, out_channels=16, m=m,
                      l=3, K=3, connect=conn, pi=0.75, n_heads=8,
                      activate_sc_alignment=False)
    model = STx_ARGVA(enc, STx_discriminator(16, 8, 1), l=3)
    return model.to(DEVICE)


@torch.no_grad()
def encode(enc, x):
    torch.manual_seed(SEED)
    enc.encode(None, x.to(DEVICE), None, None, None, None, is_single_cell=False)
    return enc.__u__.softmax(-1).detach().cpu(), enc.__v__.detach().cpu()


def fit_r(V0_list, Vt, ridge=LAM):
    K = Vt.shape[0]
    X = np.vstack([v.numpy().T for v in V0_list])
    ys = np.stack([np.tile(Vt[i].numpy(), len(V0_list)) for i in range(K)])
    from scipy.optimize import minimize
    R = np.zeros((K, K))
    cons = {"type": "eq", "fun": lambda r: r.sum() - 1.0,
            "jac": lambda r: np.ones_like(r)}
    for i in range(K):
        y = ys[i]
        def obj(r):
            res = X @ r - y
            return float(res @ res + ridge * (r @ r))
        def grad(r):
            return 2 * X.T @ (X @ r - y) + 2 * ridge * r
        sol = minimize(obj, np.full(K, 1.0 / K), jac=grad, method="SLSQP",
                       bounds=[(0.0, 1.0)] * K, constraints=cons,
                       options={"maxiter": 3000, "ftol": 1e-10, "disp": False})
        r = np.clip(sol.x, 0, None)
        R[i] = r / max(r.sum(), 1e-12)
    return R


def corr_gbm(decoder, z, y_sc, adj_true, y_st):
    adj = decoder.forward_all(z).cpu()
    en_gt = compute_neighborhood_enrichment(adj_true, y_st, n_perms=0, device="cpu")
    en_pr = compute_neighborhood_enrichment(adj, y_sc, n_perms=0, device="cpu")
    common = sorted(set(en_gt.columns) & set(en_pr.columns))
    mt = en_gt.loc[common, common].values
    mp = en_pr.loc[common, common].values
    triu = np.triu_indices(len(common), k=1)
    return pearsonr(mt[triu], mp[triu])[0]


def main():
    x_st, y_st, coord_st = load_sp("P0")
    F = x_st.shape[1]
    conn = load_ppi_connectivity(PPI, F)
    model = build_model(18, conn, F)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE), strict=False)
    model.eval()

    _, v_st = encode(model, x_st)
    ei = build_edges_auto_radius(coord_st)
    ei2 = torch.cat([ei, ei[[1, 0], :]], dim=1)
    adj_true = to_dense_adj(ei2, max_num_nodes=x_st.size(0))[0].to(torch.float32)

    S_list, V_list, Y_list, sids = [], [], [], []
    for sid in ["P0", "P1", "P2", "P3", "P4"]:
        x_sc, y_sc = load_sc(sid)
        S, v = encode(model, x_sc)
        S_list.append(S); V_list.append(v); Y_list.append(y_sc); sids.append(sid)
        print(f"  {sid}: cells={x_sc.shape[0]}", flush=True)

    R = fit_r(V_list, v_st)

    rows = []
    for sid, S, v, y in zip(sids, S_list, V_list, Y_list):
        rec = {"sample": sid}
        for a in ALPHAS:
            Ra = (1 - a) * np.eye(R.shape[0]) + a * R
            v_a = torch.tensor(Ra, dtype=torch.float32) @ v
            z = (S @ v_a).to(DEVICE)
            rec[a] = corr_gbm(model.decoder, z, y, adj_true, y_st)
        rows.append(rec)
        print(f"  {sid}: " + "  ".join(f"a={a}:{rec[a]:+.3f}" for a in ALPHAS), flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/gbm_spatial_corr_alpha.csv"
    df.to_csv(p, index=False)
    print(f"\n=== gbm mean (n={len(df)}) ===")
    for a in ALPHAS:
        print(f"  alpha {a:3.1f}: {df[a].mean():+.4f}")
    print(f"  saved {p}")


if __name__ == "__main__":
    main()
