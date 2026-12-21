#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Protocol-corrected ST-to-sc fine-tuning (finetune_v2)."""
import os
import sys
import copy
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances
from torch_geometric.utils import to_dense_adj

# Prefer the tgraasp package in the script's own directory (this script sits next to tgraasp/).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tgraasp import STx_encoder, STx_discriminator, STx_ARGVA, Alignment_Model
from tgraasp.utils import load_ppi_connectivity, compute_neighborhood_enrichment

DEFAULT_BASE = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/T-GRAASP/T-GRAASP"
DATA_SP = None  # set in main() from --base
LABEL_COL = "integrated_snn_res.0.4"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DISC_HIDDEN = 8
USE_CLUSTER = "noy"   # matches the pretrain.py default

GBM_SC_SIDS = ["P0", "P1", "P2", "P3", "P4"]
GRID_SC_SIDS = [f"r{i}c{j}" for i in range(4) for j in range(4)]  # r0c0..r3c3
# visium takes only the 16 grid slices (R1_G1..R4_G4); R1~R6 are region aggregates (200MB+), not single slices
VISIUM_SC_SIDS = [f"P1CRC_R{r}_G{g}" for r in range(1, 5) for g in range(1, 5)]

DATASETS = {
    # gbm sp is not fixed: each sample P_i aligns its own sc to its own sp (P_i <-> P_i), sp_sid set to None
    "gbm":      dict(m=18, sp_sid=None,   sc_sids=GBM_SC_SIDS,     has_sc_coord=False),
    "stereo":   dict(m=41, sp_sid="stereo", sc_sids=GRID_SC_SIDS,  has_sc_coord=True),
    "slideseq": dict(m=14, sp_sid="slideseq", sc_sids=GRID_SC_SIDS, has_sc_coord=True),
    "visium":   dict(m=38, sp_sid="visium", sc_sids=VISIUM_SC_SIDS, has_sc_coord=True),
}


# -----------------------------------------------------------------
# Data and evaluation (kept consistent with finetune.py)
# -----------------------------------------------------------------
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
        r = q * d1_med
        mask = dists <= r
        deg = mask.sum(axis=1).mean()
        if deg < target_degree * (1 - degree_tol):
            q *= 1.2
        elif deg > target_degree * (1 + degree_tol):
            q /= 1.2
        else:
            break
    row = np.repeat(np.arange(n), k_max)[mask.reshape(-1)]
    col = idx.reshape(-1)[mask.reshape(-1)]
    ei = torch.tensor(np.vstack([row, col]), dtype=torch.long)
    ei = torch.cat([ei, ei[[1, 0], :]], dim=1)
    ei = torch.unique(ei, dim=1)
    return ei[:, ei[0] != ei[1]]


def build_edges_dist_threshold(coord, distance_ref_k=100, distance_ref_rank=8, distance_margin=0.0):
    """Build edges by a fixed distance threshold (used by the old pretrain): cut = the
    rank-th smallest "distance to the k-th nearest neighbor". Returns an upper-triangular
    undirected edge list (2, E), same return format as build_edges_auto_radius."""
    xy = coord.detach().cpu().numpy()
    dst = pairwise_distances(xy, metric="euclidean")
    n = dst.shape[0]
    if n <= 2:
        return torch.empty((2, 0), dtype=torch.long)
    kth_col = min(max(distance_ref_k, 0), n - 1)
    rank = min(max(distance_ref_rank, 0), n - 1)
    cut = float(np.sort(dst[:, kth_col])[rank] + float(distance_margin))
    adj = dst < cut
    np.fill_diagonal(adj, False)
    row, col = np.nonzero(np.triu(adj))
    return torch.tensor(np.vstack([row, col]), dtype=torch.long)


def load_sp(ds, sp_sid):
    d = os.path.join(DATA_SP, ds)
    c = pd.read_csv(os.path.join(d, f"{sp_sid}_hvg_sp_data.txt"), sep=r"\s+", header=0, index_col=0)
    x = torch.tensor(c.values.T, dtype=torch.float32)
    meta = pd.read_csv(os.path.join(d, f"{sp_sid}_meta_sp.txt"), sep=r"\s+", header=0, index_col=0)
    y = torch.tensor(pd.to_numeric(meta[LABEL_COL], errors="coerce").values, dtype=torch.long)
    pos = pd.read_csv(os.path.join(d, f"{sp_sid}_position_sp.txt"), sep=r"\s+", header=0, index_col=0)
    coord = torch.tensor(pos[["x", "y"]].values, dtype=torch.float32)
    return x, y, coord


def load_sc(ds, sc_sid, has_coord):
    d = os.path.join(DATA_SP, ds, "sc")
    c = pd.read_csv(os.path.join(d, f"{sc_sid}_hvg_data.txt"), sep=r"\s+", header=0, index_col=0)
    x = torch.tensor(c.values.T, dtype=torch.float32)
    meta = pd.read_csv(os.path.join(d, f"{sc_sid}_meta.txt"), sep=r"\s+", header=0, index_col=0)
    y = torch.tensor(pd.to_numeric(meta[LABEL_COL], errors="coerce").values, dtype=torch.long)
    coord = None
    if has_coord:
        pos = pd.read_csv(os.path.join(d, f"{sc_sid}_coords.txt"), sep=r"\s+", header=0, index_col=0)
        coord = torch.tensor(pos[["x", "y"]].values, dtype=torch.float32)
    return x, y, coord


def enrich_pearson(model, x, y, adj_true, is_single_cell):
    model.eval()
    with torch.no_grad():
        z, _ = model.encode(None, x.to(DEVICE), None, None, None, None, is_single_cell=is_single_cell)
        adj_pred = model.decoder.forward_all(z).cpu()
    en_gt = compute_neighborhood_enrichment(adj_true, y, n_perms=0, device="cpu")
    en_pr = compute_neighborhood_enrichment(adj_pred, y, n_perms=0, device="cpu")
    common = sorted(set(en_gt.columns) & set(en_pr.columns))
    if len(common) < 2:
        return float("nan")
    mt = en_gt.loc[common, common].values
    mp = en_pr.loc[common, common].values
    triu = np.triu_indices(len(common), k=1)
    return pearsonr(mt[triu], mp[triu])[0]


def corr_gbm(model, x_st, y_st, coord_st, x_sc, y_sc, is_single_cell, edge_method="auto_radius", target_degree=8):
    """GBM: GT adjacency uses spatial coordinates, enrichment uses spatial labels; predicted adjacency comes from sc."""
    if edge_method == "dist_threshold":
        ei = build_edges_dist_threshold(coord_st)
    else:
        ei = build_edges_auto_radius(coord_st, target_degree=target_degree)
    ei2 = torch.cat([ei, ei[[1, 0], :]], dim=1)
    adj_true = to_dense_adj(ei2, max_num_nodes=x_st.size(0))[0].to(torch.float32)
    model.eval()
    with torch.no_grad():
        z_sc, _ = model.encode(None, x_sc.to(DEVICE), None, None, None, None, is_single_cell=is_single_cell)
        adj_pred = model.decoder.forward_all(z_sc).cpu()
    en_gt = compute_neighborhood_enrichment(adj_true, y_st, n_perms=0, device="cpu")
    en_pr = compute_neighborhood_enrichment(adj_pred, y_sc, n_perms=0, device="cpu")
    common = sorted(set(en_gt.columns) & set(en_pr.columns))
    if len(common) < 2:
        return float("nan")
    mt = en_gt.loc[common, common].values
    mp = en_pr.loc[common, common].values
    triu = np.triu_indices(len(common), k=1)
    return pearsonr(mt[triu], mp[triu])[0]


def fmt_csv(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return "nan" if np.isnan(x) else f"{x:+.4f}"
    return str(x)


def fmt_corr(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "nan"
    return f"{x:+.4f}"


# -----------------------------------------------------------------
# Model (new adapter: identity-initialization option)
# -----------------------------------------------------------------
class AlignmentModelV2(Alignment_Model):
    """Alignment module with an identity-initialization option (state-dict keys are
    identical to Alignment_Model, so the two are interchangeable when loading).

    forward(x) = x + fc3(BN(fc2(BN(fc1(BN(x)))))) + residual(x)
    With identity_init=True the last fc3 layer and residual are zero-initialized, so
    forward(x) = x (exact identity): finetuning starts exactly where the frozen model is;
    gradients still flow through both branches (zero init does not block training).
    """

    def __init__(self, input_dim, output_dim, hidden_dim=None, identity_init=False):
        super().__init__(input_dim, output_dim, hidden_dim)
        self.identity_init = identity_init
        if identity_init:
            nn.init.zeros_(self.fc3[0].weight)
            nn.init.zeros_(self.fc3[0].bias)
            nn.init.zeros_(self.residual.weight)
            nn.init.zeros_(self.residual.bias)

    def forward(self, x):
        h = self.bn1(x)
        h = self.fc1(h)
        h = self.bn2(h)
        h = self.fc2(h)
        h = self.bn3(h)
        h = self.fc3(h)
        return x + h + self.residual(x)


def build_model(m, conn, F_in, disc_hidden, init):
    enc = STx_encoder(in_channels=F_in, hidden_channels=96, out_channels=16, m=m,
                      l=3, K=3, connect=conn, pi=0.75, n_heads=8, activate_sc_alignment=False)
    model = STx_ARGVA(enc, STx_discriminator(16, disc_hidden, 1), l=3)
    model.encoder.activate_sc_alignment = True
    model.encoder.alignment_model = AlignmentModelV2(F_in, F_in, hidden_dim=4000,
                                                     identity_init=(init == "identity"))
    return model.to(DEVICE)


# -----------------------------------------------------------------
# Protocol-corrected finetune core
# -----------------------------------------------------------------
def finetune_slice(model, x_sc, sp_proto, *, proto, epochs, lr, select_by, val_frac,
                   seed, eval_fn, frozen_corr, eval_every):
    """Run finetune on a single sc slice. Returns (model, record, trace).

    record: dict(corr_epoch0, best_epoch, val_mse_final)
    trace:  list of (epoch, train_mse, val_mse, corr), where epoch can be "final"
    """
    # only alignment_model is trainable
    for pname, p in model.named_parameters():
        p.requires_grad = ("alignment_model" in pname)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-5)

    # held-out split (used only when select_by=mse; selection metric decoupled from the reported metric)
    n = x_sc.size(0)
    if select_by == "mse" and 0 < val_frac < 1:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=g)
        n_val = max(1, int(round(n * val_frac)))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
    else:
        tr_idx, val_idx = torch.arange(n), None

    x_tr = x_sc[tr_idx].to(DEVICE)
    x_val = x_sc[val_idx].to(DEVICE) if val_idx is not None else None
    sp_d = sp_proto.to(DEVICE)

    def protos(xb):
        """Call the encoder directly to get prototypes (bypassing reparameterize's per-node noise loop).
        proto='v' -> __v__ (m x d latent-space prototype); proto='m' -> __m__ (m x F gene-space prototype)."""
        u, mu, v, A, e, b = model.encoder(xb, None, None, None, None, is_single_cell_input=True)
        return (v if proto == "v" else mu), u

    def eval_point():
        model.eval()
        with torch.no_grad():
            p_tr, _ = protos(x_tr)
            tr_mse = F.mse_loss(p_tr, sp_d).item()
            va_mse = None
            if x_val is not None:
                p_va, u = protos(x_val)
                mass = u.softmax(dim=-1).sum(dim=0)   # soft mass of each prototype on the validation set
                keep = mass > 1e-3                    # drop prototype rows with no cell support in the validation set
                if int(keep.sum()) < 2:
                    keep = torch.ones_like(keep)
                va_mse = F.mse_loss(p_va[keep], sp_d[keep]).item()
            corr = eval_fn() if eval_fn is not None else None
        return tr_mse, va_mse, corr

    best = None  # (criterion, epoch, state_dict); smaller crit is better
    trace = []
    record = dict(corr_epoch0=None, best_epoch=None, val_mse_final=None)

    def consider(epoch, va_mse, corr):
        nonlocal best
        crit = None
        if select_by == "corr" and corr is not None and not np.isnan(corr):
            crit = -corr            # larger corr is better
        elif select_by == "mse" and va_mse is not None:
            crit = va_mse           # smaller val MSE is better
        if crit is None:
            return
        if best is None or crit < best[0]:
            best = (crit, epoch, copy.deepcopy(model.state_dict()))

    # epoch 0: evaluate before training (with identity init this should match frozen exactly)
    tr_mse, va_mse, corr0 = eval_point()
    record["corr_epoch0"] = corr0
    trace.append((0, tr_mse, va_mse, corr0))
    consider(0, va_mse, corr0)
    print(f"    epoch   0 | corr = {fmt_corr(corr0)}  (frozen = {fmt_corr(frozen_corr)}, "
          f"diff = {fmt_corr(corr0 - frozen_corr if corr0 is not None and frozen_corr is not None else None)})")

    for epoch in range(epochs):
        # training mode: backbone frozen in eval, only alignment_model in train
        model.train()
        model.encoder.eval()
        model.encoder.alignment_model.train()
        p_tr, _ = protos(x_tr)
        loss = F.mse_loss(p_tr, sp_d)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if (epoch + 1) % eval_every == 0 or (epoch + 1) == epochs:
            tr_mse, va_mse, corr = eval_point()
            trace.append((epoch + 1, tr_mse, va_mse, corr))
            consider(epoch + 1, va_mse, corr)
            msg = f"    epoch {epoch + 1:3d} | MSE {tr_mse:.6f}"
            if va_mse is not None:
                msg += f" | val MSE {va_mse:.6f}"
            if corr is not None:
                msg += f" | corr {fmt_corr(corr)}"
            print(msg)

    # model selection (fixed mode means the final model)
    if select_by in ("mse", "corr") and best is not None:
        model.load_state_dict(best[2])
        record["best_epoch"] = best[1]
        print(f"    selected: epoch {best[1]} by {'val MSE' if select_by == 'mse' else 'corr'}")
    else:
        record["best_epoch"] = epochs

    tr_mse, va_mse, corr_final = eval_point()
    record["val_mse_final"] = va_mse
    trace.append(("final", tr_mse, va_mse, corr_final))
    return model, record, trace


def finetune_dataset(name, cfg, args, out_dir, sc_sids):
    proto, epochs, lr = args.proto, args.epochs, args.lr
    select_by, init, val_frac, seed = args.select_by, args.init, args.val_frac, args.seed

    raw_dir = os.path.join(DATA_SP, name)
    # GBM: 5 samples each have their own sp, sc and sp are one-to-one (P_i sc <-> P_i sp);
    # other datasets (stereo/slideseq/visium) share a single sp reference.
    per_sample_sp = (name == "gbm")

    # F_in (gene count) is identical across samples: determine it from the first sample's sp (dimension only, not used for alignment)
    first_sp = sc_sids[0] if per_sample_sp else cfg["sp_sid"]
    x_first, _, _ = load_sp(name, first_sp)
    F_in = x_first.shape[1]

    ppi_file = os.path.join(raw_dir, "PPI.connect1.txt")
    conn = load_ppi_connectivity(ppi_file, F_in)

    ckpt = args.ckpt or os.path.join(raw_dir, "checkpoints", f"best_pretrain_model_{USE_CLUSTER}.pkl")
    if not os.path.exists(ckpt):
        print(f"  [skip] checkpoint not found: {ckpt} (run pretrain.py first)")
        return

    # frozen model (backbone fixed, bypassing the adapter), built/loaded only once
    frozen = build_model(cfg["m"], conn, F_in, args.disc_hidden, init)
    frozen.load_state_dict(torch.load(ckpt, map_location=DEVICE), strict=False)
    frozen.encoder.alignment_model = None   # frozen baseline strictly bypasses the adapter
    frozen.eval()

    # cache of (x_sp, y_sp, coord_sp, sp_proto) per sp_sid:
    # GBM computes once per sample; other datasets share one sp_sid, computed once and reused.
    sp_cache = {}

    def sp_ref(sp_sid):
        if sp_sid not in sp_cache:
            xs, ys, cs = load_sp(name, sp_sid)
            with torch.no_grad():
                u, mu, v, A, e, b = frozen.encoder(xs.to(DEVICE), None, None, None, None,
                                                   is_single_cell_input=False)
                p = (v if proto == "v" else mu).detach().clone()
            sp_cache[sp_sid] = (xs, ys, cs, p)
        return sp_cache[sp_sid]

    print(f"[{name}] F_in={F_in} m={cfg['m']} sc_slices={len(sc_sids)} proto={proto} "
          f"per_sample_sp={per_sample_sp} init={init} select_by={select_by} "
          f"val_frac={val_frac} seed={seed} epochs={epochs}")

    summary_rows, trace_rows = [], []
    for sc_sid in sc_sids:
        sp_sid = sc_sid if per_sample_sp else cfg["sp_sid"]
        x_sp, y_sp, coord_sp, sp_proto = sp_ref(sp_sid)

        x_sc, y_sc, coord_sc = load_sc(name, sc_sid, cfg["has_sc_coord"])

        # GT adjacency for evaluation (synthetic data)
        adj_true = None
        if cfg["has_sc_coord"]:
            if args.edge_method == "dist_threshold":
                ei = build_edges_dist_threshold(coord_sc)
            else:
                ei = build_edges_auto_radius(coord_sc, target_degree=args.target_degree)
            ei2 = torch.cat([ei, ei[[1, 0], :]], dim=1)
            adj_true = to_dense_adj(ei2, max_num_nodes=x_sc.size(0))[0].to(torch.float32)

        # frozen corr (zero-training transfer, bypassing the adapter)
        if cfg["has_sc_coord"]:
            frozen_corr = enrich_pearson(frozen, x_sc, y_sc, adj_true, is_single_cell=False)
        else:
            frozen_corr = corr_gbm(frozen, x_sp, y_sp, coord_sp, x_sc, y_sc, is_single_cell=False,
                                   edge_method=args.edge_method, target_degree=args.target_degree)
        print(f"  [{name}/{sc_sid}] frozen corr = {frozen_corr:+.4f}")

        # finetune model (same pretrain checkpoint, new adapter)
        model = build_model(cfg["m"], conn, F_in, args.disc_hidden, init)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE), strict=False)

        if cfg["has_sc_coord"]:
            eval_fn = lambda: enrich_pearson(model, x_sc, y_sc, adj_true, is_single_cell=True)
        else:
            eval_fn = lambda: corr_gbm(model, x_sp, y_sp, coord_sp, x_sc, y_sc, is_single_cell=True,
                                       edge_method=args.edge_method, target_degree=args.target_degree)

        model, rec, trace = finetune_slice(
            model, x_sc, sp_proto, proto=proto, epochs=epochs, lr=lr,
            select_by=select_by, val_frac=val_frac, seed=seed,
            eval_fn=eval_fn, frozen_corr=frozen_corr, eval_every=args.eval_every)

        corr = eval_fn()
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            tag = f"{proto}_{init}_{select_by}_s{seed}"
            torch.save(model.state_dict(), os.path.join(out_dir, f"{name}_{sc_sid}_ftv2_{tag}.pkl"))

        summary_rows.append((name, sc_sid, proto, init, select_by, val_frac, seed, epochs,
                             ckpt, frozen_corr, rec["corr_epoch0"], rec["best_epoch"], corr))
        trace_rows += [(name, sc_sid, proto, init, select_by, seed, *t, frozen_corr) for t in trace]
        print(f"  [{name}/{sc_sid}] corr = {fmt_corr(corr)}  (frozen {fmt_corr(frozen_corr)}, "
              f"epoch0 {fmt_corr(rec['corr_epoch0'])}, best_epoch {rec['best_epoch']})")

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, "corr_results_v2.csv")
        new = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        with open(csv_path, "a") as f:
            if new:
                f.write("dataset,slice,proto,init,select_by,val_frac,seed,epochs,ckpt,"
                        "corr_frozen,corr_epoch0,best_epoch,corr_final\n")
            for r in summary_rows:
                f.write(",".join(fmt_csv(x) for x in r) + "\n")
        tr_path = os.path.join(out_dir, "finetune_v2_trace.csv")
        new = not os.path.exists(tr_path) or os.path.getsize(tr_path) == 0
        with open(tr_path, "a") as f:
            if new:
                f.write("dataset,slice,proto,init,select_by,seed,epoch,train_mse,val_mse,corr,corr_frozen\n")
            for r in trace_rows:
                f.write(",".join(fmt_csv(x) for x in r) + "\n")
        print(f"wrote {csv_path} and {tr_path}")

    return summary_rows


def main():
    global DEVICE, DATA_SP
    ap = argparse.ArgumentParser(
        description="Protocol-corrected ST->sc transfer finetune (identity init + decoupled model selection)")
    ap.add_argument("dataset", choices=list(DATASETS), help="dataset: " + "/".join(DATASETS))
    ap.add_argument("--proto", default="v", choices=["v", "m"],
                    help="alignment target: v=__v__ latent-space prototype (default); m=__m__ gene-space prototype")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--init", default="identity", choices=["identity", "random"],
                    help="adapter init: identity=identity (default, epoch0 exactly equals frozen); "
                         "random=random init from the old protocol")
    ap.add_argument("--select_by", default="fixed", choices=["fixed", "mse", "corr"],
                    help="model selection: fixed=report the final epoch (default); mse=select by held-out "
                         "prototype MSE; corr=old behavior (keep the highest corr, for comparison only)")
    ap.add_argument("--val_frac", type=float, default=0.1,
                    help="fraction of cells held out when select_by=mse (default 0.1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=DEVICE, help="device: cuda / cuda:0 / cuda:1 / cpu (auto-detected by default)")
    ap.add_argument("--base", default=DEFAULT_BASE, help="T-GRAASP root directory (where data_spatial lives)")
    ap.add_argument("--out_dir", default=None,
                    help="output directory (default data_spatial/{dataset}/finetuned_v2)")
    ap.add_argument("--sc_sid", default=None, help="specify a single slice (default: loop over all)")
    ap.add_argument("--disc_hidden", type=int, default=DISC_HIDDEN, help="discriminator hidden dim (default 8)")
    ap.add_argument("--ckpt", default=None,
                    help="pretrain checkpoint path (default {dataset}/checkpoints/best_pretrain_model_noy.pkl)")
    ap.add_argument("--eval_every", type=int, default=10, help="evaluate every N epochs (default 10)")
    ap.add_argument("--edge_method", default="auto_radius", choices=["auto_radius", "dist_threshold"],
                    help="edge-building method for the GT adjacency used in corr evaluation "
                         "(consistent with pretrain: auto_radius / dist_threshold)")
    ap.add_argument("--target_degree", type=int, default=8,
                    help="target mean degree for auto_radius (consistent with pretrain, default 8; use 6 for deg6)")
    args = ap.parse_args()

    DEVICE = args.device
    DATA_SP = os.path.join(args.base, "data_spatial")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg = DATASETS[args.dataset]
    sc_sids = [args.sc_sid] if args.sc_sid else cfg["sc_sids"]
    out_dir = args.out_dir or os.path.join(DATA_SP, args.dataset, "finetuned_v2")

    print(f"\n===== finetune_v2 [{args.dataset}] proto={args.proto} init={args.init} "
          f"select_by={args.select_by} val_frac={args.val_frac} seed={args.seed} "
          f"epochs={args.epochs} lr={args.lr} device={DEVICE} disc_hidden={args.disc_hidden} "
          f"eval_every={args.eval_every} sc_sids={sc_sids if args.sc_sid else 'ALL(%d)' % len(sc_sids)} =====")
    finetune_dataset(args.dataset, cfg, args, out_dir, sc_sids)


if __name__ == "__main__":
    main()
