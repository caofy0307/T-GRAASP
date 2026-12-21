# -*- coding: utf-8 -*-
"""Recompute v-alignment and m nRMSE on data_spatial/ (R_alpha = (1-alpha)I + alpha R)."""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

BASE = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP/data_spatial"
sys.path.insert(0, "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP")
from tgraasp.models import STx_encoder                     # noqa: E402
from tgraasp.utils import load_ppi_connectivity            # noqa: E402
from align_v_R import fit_r                                # noqa: E402

OUT = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/tmp_out/data_spatial_align"
DEV = "cuda:0"
ALPHA = 0.3
SEED = 42

# pinned to the checkpoint that produced the "good results"
CKPT = {
    "stereo": "best_pretrain_model_noy.pkl",
    "slideseq": "best_pretrain_model_noy_8.pkl",
    "visium": "best_pretrain_model_noy.pkl",
}


@torch.no_grad()
def encode(enc, x, device, seed=None):
    # dropout_edge still consumes RNG under eval, so fix the seed to reproduce results
    torch.manual_seed(SEED if seed is None else seed)
    xt = torch.tensor(np.asarray(x, np.float32), device=device)
    batch = torch.zeros(xt.size(0), dtype=torch.long, device=device)
    u, m, v, *_ = enc(xt, None, None, batch, None, is_single_cell_input=False)
    return m.cpu().numpy().astype(np.float64), v.cpu().numpy().astype(np.float64)


TG_ROOT = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP"


def pick_ckpt(ds):
    """Pin to the checkpoint that produced the "good results" (overridable via env var)."""
    name = os.environ.get("DS_CKPT", CKPT.get(ds))
    return f"{BASE}/{ds}/checkpoints/{name}"


def build(ds, device):
    st_path = f"{BASE}/{ds}/{ds}_hvg_sp_data.txt"
    st = pd.read_csv(st_path, sep=r"\s+", engine="python", index_col=0)
    F = st.shape[0]
    x_st = st.T.to_numpy(np.float64)

    ck = pick_ckpt(ds)
    sd = torch.load(ck, map_location="cpu", weights_only=False)
    M = int(sd["encoder.fc1.4.weight"].shape[0])
    conn = load_ppi_connectivity(f"{BASE}/{ds}/PPI.connect1.txt", F)
    enc = STx_encoder(in_channels=F, hidden_channels=96, out_channels=16, m=M,
                      l=3, connect=conn, pi=0.75, n_heads=8, K=3,
                      activate_sc_alignment=False)
    sd2 = {k.replace("encoder.", "", 1): v for k, v in sd.items() if k.startswith("encoder.")}
    missing, unexpected = enc.load_state_dict(sd2, strict=False)
    print(f"  ckpt={os.path.basename(ck)}  F={F}  M={M}  missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    return enc.to(device).eval(), x_st


def fit_Rv(V0, Vt, ridge=1e-3):
    K = Vt.shape[0]
    X = np.vstack([v.T for v in V0])
    ys = np.stack([np.tile(Vt[i], len(V0)) for i in range(K)])
    return fit_r(X, ys, ridge)


def nrmse(X, Mst):
    raw, row = [], []
    for i in range(X.shape[0]):
        a, b = X[i], Mst[i]
        raw.append(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
        an = a / max(np.linalg.norm(a), 1e-12)
        bn = b / max(np.linalg.norm(b), 1e-12)
        row.append(np.linalg.norm(an - bn) / max(np.linalg.norm(bn), 1e-12))
    return float(np.mean(raw)), float(np.mean(row))


def run(ds):
    device = torch.device(DEV)
    print(f"\n=== {ds} ===", flush=True)
    enc, x_st = build(ds, device)
    m_st, v_st = encode(enc, x_st, device)
    print(f"  ST {x_st.shape}  m_st {m_st.shape}  v_st {v_st.shape}", flush=True)

    files = sorted(glob.glob(f"{BASE}/{ds}/sc/*_hvg_data.txt"))
    M0, V0, pids = [], [], []
    for f in files:
        pid = os.path.basename(f).replace("_hvg_data.txt", "")
        d = pd.read_csv(f, sep=r"\s+", engine="python", index_col=0)
        x = d.T.to_numpy(np.float64)
        m0, v0 = encode(enc, x, device)
        M0.append(m0); V0.append(v0); pids.append(pid)
        print(f"  {pid}: {x.shape[0]} cells", flush=True)

    Rv = fit_Rv(V0, v_st)
    R = (1 - ALPHA) * np.eye(Rv.shape[0]) + ALPHA * Rv

    rows = []
    for pid, m0 in zip(pids, M0):
        br, bw = nrmse(m0, m_st)
        ar, aw = nrmse(R @ m0, m_st)
        rows.append({"patch": pid, "before_raw": br, "after_raw": ar, "delta_raw": ar - br,
                     "before_row": bw, "after_row": aw, "delta_row": aw - bw})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{ds}_nrmse.csv"
    df.to_csv(p, index=False)

    b_raw, a_raw = df.before_raw.values, df.after_raw.values
    b_row, a_row = df.before_row.values, df.after_row.values
    print(f"  raw {b_raw.mean():.4f} -> {a_raw.mean():.4f} "
          f"({(a_raw<b_raw).sum()}/{len(df)}, p={wilcoxon(a_raw,b_raw,alternative='less').pvalue:.2g})")
    print(f"  row {b_row.mean():.4f} -> {a_row.mean():.4f} "
          f"({(a_row<b_row).sum()}/{len(df)}, p={wilcoxon(a_row,b_row,alternative='less').pvalue:.2g})")
    print(f"  saved {p}", flush=True)
    return {"dataset": ds, "n": len(df),
            "before_raw": b_raw.mean(), "after_raw": a_raw.mean(),
            "delta_raw": (a_raw - b_raw).mean(), "improved_raw": int((a_raw < b_raw).sum()),
            "p_raw": wilcoxon(a_raw, b_raw, alternative="less").pvalue,
            "before_row": b_row.mean(), "after_row": a_row.mean(),
            "delta_row": (a_row - b_row).mean(), "improved_row": int((a_row < b_row).sum()),
            "p_row": wilcoxon(a_row, b_row, alternative="less").pvalue}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    sums = [run(ds) for ds in (sys.argv[1:] or ["stereo", "slideseq", "visium"])]
    pd.DataFrame(sums).to_csv(f"{OUT}/summary.csv", index=False)
    print(f"\nsaved {OUT}/summary.csv")
