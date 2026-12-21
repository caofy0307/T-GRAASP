# -*- coding: utf-8 -*-
"""Spatial corr (enrichment Pearson) under v-alignment with alpha shrinkage (v_alpha = (1-alpha)v_sc0 + alpha v_sc)."""
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from torch_geometric.utils import to_dense_adj

sys.path.insert(0, "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP")
from tgraasp import STx_encoder, STx_discriminator, STx_ARGVA, Alignment_Model  # noqa: E402
from tgraasp.utils import load_ppi_connectivity, compute_neighborhood_enrichment  # noqa: E402

BASE = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP"
DATA_SP = os.path.join(BASE, "data_spatial")
LABEL_COL = "integrated_snn_res.0.4"
DEVICE = "cuda:0"
SEED = 42
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]

GRID = [f"r{i}c{j}" for i in range(4) for j in range(4)]
VISIUM = [f"P1CRC_R{r}_G{g}" for r in range(1, 5) for g in range(1, 5)]

CFG = {
    "stereo":   dict(m=41, sp_sid="stereo",   sids=GRID,
                     ckpt="final_pretrain_model_noy.pkl"),
    "slideseq": dict(m=14, sp_sid="slideseq", sids=GRID,
                     ckpt="final_pretrain_model_noy_8.pkl"),
    "visium":   dict(m=38, sp_sid="visium",   sids=VISIUM,
                     ckpt="final_pretrain_model_noy.pkl"),
}
OUT = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/tmp_out/spatial_corr_alpha"

from sklearn.neighbors import NearestNeighbors  # noqa: E402


def build_edges_auto_radius(coord, k_max=50, target_degree=8, degree_tol=0.25, max_iter=15):
    xy = coord.detach().cpu().numpy()
    n = xy.shape[0]
    if n <= 2:
        return torch.empty((2, 0), dtype=torch.long)
    k_max = min(k_max, n - 1)
    nbrs = NearestNeighbors(n_neighbors=k_max + 1, metric="euclidean").fit(xy)
    dists, idx = nbrs.kneighbors(xy)
    dists, idx = dists[:, 1:], idx[:, 1:]
    d1_med = float(np.median(dists[:, 0]))
    if not np.isfinite(d1_med) or d1_med <= 0:
        d1_med = float(np.mean(dists[:, 0]))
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


def build_model(m, conn, F, with_alignment):
    enc = STx_encoder(in_channels=F, hidden_channels=96, out_channels=16, m=m,
                      l=3, K=3, connect=conn, pi=0.75, n_heads=8,
                      activate_sc_alignment=False)
    model = STx_ARGVA(enc, STx_discriminator(16, 8, 1), l=3)
    if with_alignment:
        model.encoder.activate_sc_alignment = True
        model.encoder.alignment_model = Alignment_Model(F, F, hidden_dim=4000)
    return model.to(DEVICE)


def load_st(ds, sid):
    d = os.path.join(DATA_SP, ds)
    c = pd.read_csv(os.path.join(d, f"{sid}_hvg_sp_data.txt"), sep=r"\s+", header=0, index_col=0)
    x = torch.tensor(c.values.T, dtype=torch.float32)
    return x


def load_sc(ds, sid):
    d = os.path.join(DATA_SP, ds, "sc")
    c = pd.read_csv(os.path.join(d, f"{sid}_hvg_data.txt"), sep=r"\s+", header=0, index_col=0)
    x = torch.tensor(c.values.T, dtype=torch.float32)
    meta = pd.read_csv(os.path.join(d, f"{sid}_meta.txt"), sep=r"\s+", header=0, index_col=0)
    y = torch.tensor(pd.to_numeric(meta[LABEL_COL], errors="coerce").values, dtype=torch.long)
    pos = pd.read_csv(os.path.join(d, f"{sid}_coords.txt"), sep=r"\s+", header=0, index_col=0)
    coord = torch.tensor(pos[["x", "y"]].values, dtype=torch.float32)
    return x, y, coord


@torch.no_grad()
def encode_v(enc, x, single_cell):
    torch.manual_seed(SEED)
    enc.encode(None, x.to(DEVICE), None, None, None, None, is_single_cell=single_cell)
    return enc.__u__.softmax(-1).detach().clone(), enc.__v__.detach().clone()


def enrich_corr(decoder, z, y, adj_true):
    adj = decoder.forward_all(z).cpu()
    en_gt = compute_neighborhood_enrichment(adj_true, y, n_perms=0, device="cpu")
    en_pr = compute_neighborhood_enrichment(adj, y, n_perms=0, device="cpu")
    common = sorted(set(en_gt.columns) & set(en_pr.columns))
    if len(common) < 2:
        return float("nan")
    mt = en_gt.loc[common, common].values
    mp = en_pr.loc[common, common].values
    triu = np.triu_indices(len(common), k=1)
    return pearsonr(mt[triu], mp[triu])[0]


def run(ds):
    cfg = CFG[ds]
    x_sp = load_st(ds, cfg["sp_sid"])
    F = x_sp.shape[1]
    conn = load_ppi_connectivity(os.path.join(DATA_SP, ds, "PPI.connect1.txt"), F)
    ckpt = os.path.join(DATA_SP, ds, "checkpoints", cfg["ckpt"])

    pre = build_model(cfg["m"], conn, F, False)
    pre.load_state_dict(torch.load(ckpt, map_location=DEVICE), strict=False)
    pre.eval()

    rows = []
    for sid in cfg["sids"]:
        pkl = os.path.join(DATA_SP, ds, "finetuned", f"{ds}_{sid}_finetuned_v.pkl")
        if not os.path.exists(pkl):
            print(f"  [skip] {sid}: no finetuned model", flush=True)
            continue
        x_sc, y_sc, coord = load_sc(ds, sid)
        ei = build_edges_auto_radius(coord)
        ei2 = torch.cat([ei, ei[[1, 0], :]], dim=1)
        adj_true = to_dense_adj(ei2, max_num_nodes=x_sc.size(0))[0].to(torch.float32)

        S, v0 = encode_v(pre, x_sc, False)
        S = S.cpu(); v0 = v0.cpu().numpy()

        ft = build_model(cfg["m"], conn, F, True)
        ft.load_state_dict(torch.load(pkl, map_location=DEVICE), strict=False)
        ft.eval()
        _, v1 = encode_v(ft, x_sc, True)
        v1 = v1.cpu().numpy()

        rec = {"slice": sid}
        for a in ALPHAS:
            v = (1 - a) * v0 + a * v1
            z = torch.tensor(S.numpy() @ v, dtype=torch.float32, device=DEVICE)
            rec[a] = enrich_corr(ft.decoder, z, y_sc, adj_true)
        rows.append(rec)
        print(f"  {sid}: " + "  ".join(f"a={a}:{rec[a]:+.3f}" for a in ALPHAS), flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/{ds}_spatial_corr_alpha.csv", index=False)
    print(f"\n=== {ds} mean (n={len(df)}) ===")
    for a in ALPHAS:
        print(f"  alpha {a:3.1f}: {df[a].mean():+.4f}")
    print(f"  saved {OUT}/{ds}_spatial_corr_alpha.csv")


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["stereo", "slideseq", "visium"]):
        run(ds)
