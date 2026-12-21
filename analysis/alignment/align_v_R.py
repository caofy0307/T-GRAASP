# -*- coding: utf-8 -*-
"""Fit a row-stochastic R in cluster-prototype space (v_st = R v_sc0) and evaluate nRMSE / Jaccard."""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.stats import wilcoxon

sys.path.insert(0, "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP")
from tgraasp.models import STx_encoder, Alignment_Model          # noqa: E402
from tgraasp.utils import load_ppi_connectivity                 # noqa: E402

OUT = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/tmp_out"
TOP, EPS = 5, 1e-12
DEV = "cuda:0"

CFG = {
    "stereo": dict(
        sc_dir="/home/ubuntu/sda1/qiyuan/fengyang/Stereo_seq/raw1",
        st_data="/home/ubuntu/sda1/qiyuan/fengyang/Stereo_seq/pseudo_ST/simulate_10pct_mean_data.csv",
        st_label="/home/ubuntu/sda1/qiyuan/fengyang/Stereo_seq/pseudo_ST/simulate_10pct_label.csv",
        ckpt="/home/ubuntu/sda1/qiyuan/fengyang/Stereo_seq/pseudo_ST/finetuned_result/best_finetune_model.pkl",
        ppi="/home/ubuntu/sda1/qiyuan/fengyang/Stereo_seq/PPI.connect_400.txt",
        F=2592, M=41, preprocess="identity", sep=","),
    "slide": dict(
        sc_dir="/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/data/slideseqv2/raw1",
        st_data="/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/data/slideseqv2/pseudo_ST/slideseqv2_grid_mean_data.csv",
        st_label="/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/data/slideseqv2/pseudo_ST/slideseqv2_grid_label.csv",
        ckpt="/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/data/slideseqv2/finetuned_result/best_finetune_model.pkl",
        ppi="/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/data/slideseqv2/PPI.connect.txt",
        F=3000, M=14, preprocess="norm_log", sep=","),
}


def preprocess(x, mode):
    x = np.asarray(x, dtype=np.float32)
    if mode == "norm_log":
        s = x.sum(axis=1, keepdims=True)
        x = np.log1p(x / np.maximum(s, 1e-12) * 1e4)
    return x


def softmax_np(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def row_norm(m):
    m = np.clip(np.asarray(m, dtype=np.float64), 0, None)
    return m / np.maximum(m.sum(axis=1, keepdims=True), 1e-12)


def column_z(m):
    mu = m.mean(0, keepdims=True); sd = m.std(0, keepdims=True)
    return np.divide(m - mu, sd, out=np.zeros_like(m), where=sd > 1e-12)


def topn(v, n=TOP):
    return set(np.argsort(v)[-n:].tolist())


def evaluate(Ps, Pst):
    Zst = column_z(Pst); rs, js = [], []
    for P in Ps:
        z = column_z(P)
        for k in range(P.shape[0]):
            sel = np.unique(list(topn(P[k]) | topn(Pst[k])))
            rs.append(np.corrcoef(z[k, sel], Zst[k, sel])[0, 1]
                      if sel.size >= 3 and z[k, sel].std() > EPS
                      and Zst[k, sel].std() > EPS else np.nan)
            js.append(len(topn(P[k]) & topn(Pst[k])) / len(topn(P[k]) | topn(Pst[k])))
    return np.array(rs), np.array(js)


def load_model(cfg, device):
    conn = load_ppi_connectivity(cfg["ppi"], cfg["F"])
    sd = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
    enc_sd = {k.replace("encoder.", "", 1): v for k, v in sd.items()
              if k.startswith("encoder.")}
    enc = STx_encoder(in_channels=cfg["F"], hidden_channels=96, out_channels=16,
                      m=cfg["M"], l=3, connect=conn, pi=0.75, n_heads=8, K=3,
                      activate_sc_alignment=True)
    enc.alignment_model = Alignment_Model(cfg["F"], cfg["F"], hidden_dim=4000)
    missing, unexpected = enc.load_state_dict(enc_sd, strict=False)
    assert not missing and not unexpected, (missing[:3], unexpected[:3])
    return enc.to(device).eval()


@torch.no_grad()
def encode3(enc, x, device, single_cell):
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    batch = torch.zeros(xt.size(0), dtype=torch.long, device=device)
    u, m, v, *_ = enc(xt, None, None, batch, None, is_single_cell_input=single_cell)
    return (u.cpu().numpy().astype(np.float64),
            m.cpu().numpy().astype(np.float64),
            v.cpu().numpy().astype(np.float64))


def fit_r(X, ys, ridge=1e-3):
    """Row-stochastic R (each row sums to 1, non-negative), solved row-by-row via SLSQP. X:[N,K], ys:[K,N]."""
    K = ys.shape[0]
    R = np.zeros((K, K))
    cons = {"type": "eq", "fun": lambda r: np.sum(r) - 1.0,
            "jac": lambda r: np.ones_like(r)}
    for i in range(K):
        y = ys[i]
        def obj(r):
            res = X @ r - y
            return np.sum(res ** 2) + ridge * np.sum(r ** 2)
        def grad(r):
            res = X @ r - y
            return 2 * (X.T @ res) + 2 * ridge * r
        sol = minimize(obj, np.full(K, 1.0 / K), jac=grad, method="SLSQP",
                       bounds=[(0.0, 1.0)] * K, constraints=cons,
                       options={"maxiter": 3000, "ftol": 1e-10, "disp": False})
        r = np.clip(sol.x, 0, None)
        R[i] = r / max(r.sum(), 1e-12)
    return R


def fit_R_v(V0_list, Vt, ridge=1e-3):
    """v space: one V0 [K,16] per patch, target Vt [K,16].
    X = vstack(V0.T) -> [(P*16), K]; y_i = tile(Vt[i], P)."""
    X = np.vstack([V0.T for V0 in V0_list])
    ys = np.stack([np.tile(Vt[i], len(V0_list)) for i in range(Vt.shape[0])])
    return fit_r(X, ys, ridge)


def fit_R_m(M0_list, Mt, ridge=1e-3):
    X = np.vstack([M0.T for M0 in M0_list])
    ys = np.stack([np.tile(Mt[i], len(M0_list)) for i in range(Mt.shape[0])])
    return fit_r(X, ys, ridge)


def fit_R_m_perpatch(M0_list, M1_list, ridge=1e-3):
    """Target differs per patch (m_sc0 -> m_sc)."""
    X = np.vstack([M0.T for M0 in M0_list])
    K = M1_list[0].shape[0]
    ys = np.stack([np.concatenate([M1[i, :] for M1 in M1_list]) for i in range(K)])
    return fit_r(X, ys, ridge)


def run(name):
    cfg = CFG[name]
    device = torch.device(DEV)
    enc = load_model(cfg, device)
    print(f"\n=== {name} ===", flush=True)

    st_lab_raw = pd.read_csv(cfg["st_label"], sep=cfg["sep"], index_col=0)
    class_names = list(st_lab_raw.columns)
    st_df = pd.read_csv(cfg["st_data"], sep=cfg["sep"], index_col=0)
    common = st_df.index.intersection(st_lab_raw.index)
    st_df = st_df.loc[common]; st_lab = st_lab_raw.loc[common, class_names]
    x_st = preprocess(st_df.values, cfg["preprocess"])
    u_st, m_st, v_st = encode3(enc, x_st, device, single_cell=False)
    S_st = softmax_np(u_st, axis=1)
    A_st = S_st.T @ st_lab.values.astype(np.float64)
    P_st = row_norm(A_st)
    print(f"  ST n={x_st.shape[0]}  v_st={v_st.shape}", flush=True)

    patch_files = sorted(glob.glob(os.path.join(cfg["sc_dir"], "r*c*_data.csv")))
    V0_list, V1_list, M0_list, M1_list, A0_list = [], [], [], [], []
    for pf in patch_files:
        pid = os.path.basename(pf).replace("_data.csv", "")
        x_df = pd.read_csv(pf, sep=cfg["sep"], index_col=0)
        lab_df = pd.read_csv(os.path.join(cfg["sc_dir"], f"{pid}_label.csv"),
                             sep=cfg["sep"], index_col=0)
        com = x_df.index.intersection(lab_df.index)
        x_df = x_df.loc[com]
        lab = lab_df.loc[com, "annotation"].astype(str)
        idx = np.array([class_names.index(a) if a in class_names else -1 for a in lab])
        keep = idx >= 0
        x = preprocess(x_df.values[keep], cfg["preprocess"])
        idx = idx[keep]
        u_sc, m_sc, v_sc = encode3(enc, x, device, single_cell=True)
        _, m_sc0, v_sc0 = encode3(enc, x, device, single_cell=False)
        S_sc = softmax_np(u_sc, axis=1)
        Y = np.eye(cfg["M"])[idx]
        A0_list.append(S_sc.T @ Y)
        V0_list.append(v_sc0); V1_list.append(v_sc)
        M0_list.append(m_sc0); M1_list.append(m_sc)
    print(f"  SC patches={len(V0_list)}  v_sc0={V0_list[0].shape}", flush=True)

    P0 = [row_norm(A) for A in A0_list]
    variants = {}

    def add(tag, R):
        P1 = [row_norm(R @ A) for A in A0_list]
        r, j = evaluate(P1, P_st)
        variants[tag] = (R, r, j)

    add("baseline", np.eye(cfg["M"]))
    R = fit_R_v(V0_list, v_st);  add("R_v0s", R)
    R = fit_R_v(V1_list, v_st);  add("R_vs", R)
    R = fit_R_m(M0_list, m_st);  add("R_m0s", R)
    R = fit_R_m_perpatch(M0_list, M1_list); add("R_m0sc", R)

    r0, j0 = evaluate(P0, P_st)
    print(f"  baseline: pearson {np.nanmean(r0):+.4f}  jaccard {np.nanmean(j0):+.4f}")
    print(f"  {'variant':10s} {'pearson':>9s} {'dP':>8s} {'p':>9s}   {'jaccard':>9s} {'dJ':>8s} {'p':>9s}  diag_mean")
    for tag, (R, r, j) in variants.items():
        mP = np.isfinite(r0) & np.isfinite(r)
        mJ = np.isfinite(j0) & np.isfinite(j)
        pP = wilcoxon(r[mP], r0[mP]).pvalue if np.any(r[mP] != r0[mP]) else 1.0
        pJ = wilcoxon(j[mJ], j0[mJ]).pvalue if np.any(j[mJ] != j0[mJ]) else 1.0
        print(f"  {tag:10s} {np.nanmean(r):+.4f} {np.nanmean(r)-np.nanmean(r0):+.4f} "
              f"{pP:9.2g}   {np.nanmean(j):+.4f} {np.nanmean(j)-np.nanmean(j0):+.4f} "
              f"{pJ:9.2g}  {np.diag(R).mean():.3f}")

    # add cross-patch shrinkage (LOO) on top, to see if it can improve over R_v
    Rv = variants["R_v0s"][0]
    P1 = [row_norm(Rv @ A) for A in A0_list]
    print("\n  + LOO patch-mean shrinkage on top of R_v0s:")
    for a in [0.2, 0.5, 0.75]:
        Q = []
        for i in range(len(P1)):
            M = np.mean([P1[j] for j in range(len(P1)) if j != i], 0)
            Q.append(row_norm((1 - a) * P1[i] + a * M))
        r, j = evaluate(Q, P_st)
        mJ = np.isfinite(j0) & np.isfinite(j)
        print(f"    a={a:<4} pearson {np.nanmean(r):+.4f}  jaccard {np.nanmean(j):+.4f} "
              f"(d {np.nanmean(j)-np.nanmean(j0):+.4f})")


if __name__ == "__main__":
    for nm in (sys.argv[1:] or ["stereo", "slide"]):
        run(nm)
