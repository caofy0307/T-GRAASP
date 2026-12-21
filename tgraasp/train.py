import os
import copy
import logging
import random
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.nn.utils import clip_grad_value_
from scipy.stats import pearsonr
from sklearn.metrics import adjusted_rand_score, accuracy_score, normalized_mutual_info_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGLoader

from tgraasp.models import Alignment_Model
from tgraasp.utils import cal_auc_ap_acc, compute_block_matrix, compare_block_matrices,compute_neighborhood_enrichment
from tgraasp.CustomFunc import onehot_to_label, sqrtm

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Reproducibility helper."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(log_dir: str, name: str = "tgraasp") -> logging.Logger:
    """Create a logger that writes to both console and file."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(f"{name}_{id(log_dir)}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")
        # console
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        # file
        fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# ---------------------------------------------------------------------
# Unified Trainer
# ---------------------------------------------------------------------
# class TGraaspTrainer:
import os
import copy
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.nn.utils import clip_grad_value_
from torch_geometric.loader import DataLoader as PyGLoader
from torch_geometric.data import Data
from sklearn.metrics import adjusted_rand_score, accuracy_score, normalized_mutual_info_score
from scipy.stats import pearsonr




class TGraaspTrainer:
    def __init__(self, model, sp_graph_list, F_inputs, sc_graph_list, sp_adj_list=None, device="cuda",
                 pretrain_epochs=50, save_dir="./checkpoints", log_dir="./logs", use_cluster="y",
                 model_path=None, final_model_path=None):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.graphs = sp_graph_list
        self.sc_graphs = sc_graph_list
        self.adj = sp_adj_list
        self.F_inputs = F_inputs
        self.loader = PyGLoader(self.graphs, batch_size=1, shuffle=False)
        self.model = model.to(self.device)
        self.optimizer = Adam(self.model.encoder.parameters(), lr=1e-4, weight_decay=1e-5)
        self.pretrain_epochs = pretrain_epochs

        # cluster_loss: use real labels (y) or no labels (noy)
        # "y"  -> loss += cluster_loss(None, data.y)
        # "noy"-> loss += cluster_loss(None, None)
        self.use_cluster = use_cluster

        # Save directories
        self.save_dir = save_dir
        self.log_dir = log_dir
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        # Model output paths: prefer the explicitly passed model_path / final_model_path,
        # otherwise auto-name by save_dir + use_cluster. pretrain() writes here.
        self.model_path = model_path if model_path is not None else os.path.join(
            self.save_dir, f"best_pretrain_model_{self.use_cluster}.pkl")
        self.final_model_path = final_model_path if final_model_path is not None else os.path.join(
            self.save_dir, f"final_pretrain_model_{self.use_cluster}.pkl")
        # Ensure the parent directories of output files exist (model_path may be an explicit file path)
        for _p in (self.model_path, self.final_model_path):
            _d = os.path.dirname(_p)
            if _d:
                os.makedirs(_d, exist_ok=True)

    def pretrain(self):
        logger = setup_logger(self.log_dir, name="pretrain")
        l2_lambda = 0.001

        best_auc = -float('inf')
        best_epoch = 0

        logger.info("=" * 60)
        logger.info("  Start Pretrain")
        logger.info("=" * 60)

        for epoch in range(1, self.pretrain_epochs + 1):
            running_loss = 0.0
            for data in self.loader:
                self.model.train()
                data = data.to(self.device)
                z, _ = self.model.encode(None, data.x, None, None, None, None)
                w = self.model.__u__
                cl = w.cpu().softmax(dim=-1)
                for _ in range(5):
                    self.model.discriminator.train()
                    disc_optimizer = Adam(self.model.discriminator.parameters(), lr=1e-4)
                    disc_optimizer.zero_grad()
                    disc_loss = self.model.discriminator_loss(z, None, None)
                    disc_loss.backward(retain_graph=True)
                    disc_optimizer.step()
                loss = 0
                loss = loss + self.model.reg_loss(z, None, None)
                loss = loss + 10 * self.model.recon_loss(z, data.pos_edge, data.train_edge_index,
                                                          data.test_edge_index, None)
                if self.use_cluster == "y":
                    loss = loss + self.model.cluster_loss(None, data.y)
                else:  # "noy"
                    loss = loss + self.model.cluster_loss(None, None)
                loss = loss + (1 / data.num_nodes) * self.model.kl_loss()
                l2_regularization = torch.tensor(0., requires_grad=True, device=self.device)
                for name, param in self.model.encoder.named_parameters():
                    if 'bias' not in name:
                        l2_regularization = l2_regularization + torch.norm(param, p=2)
                loss = loss + l2_lambda * l2_regularization
                self.optimizer.zero_grad()
                loss.backward()
                clip_grad_value_(self.model.encoder.parameters(), 0.1)
                self.optimizer.step()
                running_loss += loss.item()

            with torch.no_grad():
                self.model.eval()
                data = self.graphs[0].to(self.device)
                z, _ = self.model.encode(None, data.x, None, None, None, None)
                w = self.model.__u__
                cl = w.cpu().softmax(dim=-1)
                ari1 = adjusted_rand_score(onehot_to_label(cl.t()).values.reshape(-1), data.y.cpu())
                acc1 = accuracy_score(data.y.cpu(), onehot_to_label(cl.t()).values.reshape(-1))
                nmi1 = normalized_mutual_info_score(data.y.cpu(), onehot_to_label(cl.t()).values.reshape(-1))
                adj = self.model.decoder.forward_all(z)
                auroc1, ap_score1, acc_score1 = cal_auc_ap_acc(1, data.test_edge_index, z, adj, data.neg_edge)
                auc = np.mean(auroc1)
                ap = np.mean(ap_score1)
                acc = np.mean(acc_score1)

                msg = (f"[Pretrain] Epoch {epoch:03d} | Loss {running_loss:.4f} | "
                       f"ARI {ari1:.3f} | ACC {acc1:.3f} | NMI {nmi1:.3f} | "
                       f"AUC {auc:.3f} | AP {ap:.3f} | ACC1 {acc:.3f}")
                logger.info(msg)

                # Save the best pretrain model
                if auc > best_auc:
                    best_auc = auc
                    best_epoch = epoch
                    torch.save(self.model.state_dict(), self.model_path)
                    logger.info(f"  -> New best pretrain! ARI={best_auc:.4f}, saved to {self.model_path}")

        # Save the final model after training ends
        torch.save(self.model.state_dict(), self.final_model_path)
        logger.info(f"\nPretrain complete. Best epoch: {best_epoch}, Best AUC: {best_auc:.4f}")
        logger.info(f"Final model saved to {self.final_model_path}")

    def _precompute_spatial_targets_v2(self):
        """Precompute spatial Z, M, and the cluster-level sigma(ZZ^T)."""
        spatial_targets = []
        self.model.eval()
        with torch.no_grad():
            for i in range(len(self.graphs)):
                data = self.graphs[i].to(self.device)
                z_spatial, _ = self.model.encode(
                    None, data.x, None, None, None, None, is_single_cell=False
                )
                adj_cluster = self.model.decoder.forward_all(z_spatial)
                adj_cluster = self.adj[i]
                spatial_targets.append({
                    'z': z_spatial.clone().detach(),
                    'm': self.model.__m__.clone().detach(),
                    'adj_cluster': adj_cluster.clone().detach(),
                    'data': data
                })
                print(f"    Spatial[{i}]: Z shape={z_spatial.shape}, "
                      f"adj shape={adj_cluster.shape}, "
                      f"M shape={self.model.__m__.shape}")
        return spatial_targets


    def finetune(self, epochs=200, patience=30, lr=1e-4,
                lambda_recon=1.0, lambda_mse=1.0,
                n_perms=500, eval_spatial_idx=None):
        logger = setup_logger(self.log_dir, name="finetune")

        logger.info("=" * 60)
        logger.info("  Fine-tuning [V1+V2 Merged, Auto-Balanced]")
        logger.info("=" * 60)

        # ---- Activate alignment ----
        self.model.encoder.activate_sc_alignment = True
        if self.model.encoder.alignment_model is None:
            self.model.encoder.alignment_model = Alignment_Model(
                input_dim=self.F_inputs, output_dim=self.F_inputs, hidden_dim=4000
            ).to(self.device)

        # ---- Precompute SP ground-truth enrichment (same as V1) ----
        logger.info(f"  Pre-computing Spatial Enrichment GT (n_perms={n_perms})...")
        spatial_enrich_gt_list = []
        for i in range(len(self.graphs)):
            en_gt = compute_neighborhood_enrichment(
                self.adj[i], self.graphs[i].y, n_perms=n_perms, device=str(self.device)
            )
            spatial_enrich_gt_list.append(en_gt)
            logger.info(f"    SP[{i}] enrichment shape: {en_gt.shape}")

        # ---- Precompute spatial targets ----
        logger.info("  Pre-computing spatial targets...")
        spatial_targets = self._precompute_spatial_targets_v2()

        # ---- Precompute SP cluster centroids ----
        sp_cluster_centroids = []
        for i in range(len(self.graphs)):
            data_i = self.graphs[i].to(self.device)
            z_sp_i = spatial_targets[i]['z']
            y_sp_i = data_i.y.long()
            num_classes = int(y_sp_i.max().item()) + 1
            one_hot = F.one_hot(y_sp_i, num_classes).float()
            counts = one_hot.sum(0).clamp(min=1).unsqueeze(1)
            centroids = (one_hot.T @ z_sp_i) / counts
            sp_cluster_centroids.append(centroids)
            logger.info(f"    SP[{i}] centroids: {centroids.shape}")

        # ---- Check __m__ dimensionality ----
        z_dim = sp_cluster_centroids[0].shape[1]
        m_dim = spatial_targets[0]['m'].shape[1]
        use_m_for_mse = (m_dim == z_dim)
        logger.info(f"  __m__ dim={m_dim}, z dim={z_dim}, use_m_for_mse={use_m_for_mse}")

        # ---- Freeze parameters ----
        for name, param in self.model.named_parameters():
            param.requires_grad = ("alignment_model" in name)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        logger.info(f"  Trainable params: {sum(p.numel() for p in trainable_params)}")

        finetune_optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            finetune_optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-6
        )

        num_spatial = len(self.graphs)
        sc_data = self.sc_graphs[0].to(self.device)
        y_sc = sc_data.y.long()
        num_classes_sc = int(y_sc.max().item()) + 1

        if eval_spatial_idx is not None:
            eval_indices = [eval_spatial_idx] if isinstance(eval_spatial_idx, int) else eval_spatial_idx
        else:
            eval_indices = list(range(num_spatial))

        # ---- Warmup: compute auto-scale ----
        logger.info("  Computing auto-scale...")
        self.model.train()
        with torch.no_grad():
            z_w, _ = self.model.encode(None, sc_data.x, None, None, None, None, is_single_cell=True)
            one_hot_w = F.one_hot(y_sc, num_classes_sc).float()
            counts_w = one_hot_w.sum(0).clamp(min=1).unsqueeze(1)
            sc_cen_w = (one_hot_w.T @ z_w) / counts_w

            # raw_recon = 0.0
            # for i in range(num_spatial):
            #     sp_cen = sp_cluster_centroids[i]
            #     K = min(sc_cen_w.shape[0], sp_cen.shape[0])
            #     adj_sc_w = torch.sigmoid(sc_cen_w[:K] @ sc_cen_w[:K].T)
            #     adj_sp_w = torch.sigmoid(sp_cen[:K] @ sp_cen[:K].T)
            #     raw_recon += F.mse_loss(adj_sc_w, adj_sp_w).item()
            # raw_recon /= num_spatial


            # Warmup: compute raw_recon
            raw_recon = 0.0
            for i in range(num_spatial):
                sp_cen = sp_cluster_centroids[i]
                K = min(sc_cen_w.shape[0], sp_cen.shape[0])
                
                # ✅ Same normalization
                sc_n = F.normalize(sc_cen_w[:K], dim=1)
                sp_n = F.normalize(sp_cen[:K], dim=1)
                
                adj_sc_w = torch.sigmoid(sc_n @ sc_n.T)
                adj_sp_w = torch.sigmoid(sp_n @ sp_n.T)
                raw_recon += F.mse_loss(adj_sc_w, adj_sp_w).item()
            raw_recon /= num_spatial


            raw_mse = 0.0
            for i in range(num_spatial):
                if use_m_for_mse:
                    src = self.model.__m__
                    tgt = spatial_targets[i]['m']
                else:
                    src = sc_cen_w
                    tgt = sp_cluster_centroids[i]
                K_m = min(src.shape[0], tgt.shape[0])
                raw_mse += F.mse_loss(src[:K_m], tgt[:K_m]).item()
            raw_mse /= num_spatial

        if raw_recon > 1e-8 and raw_mse > 1e-8:
            recon_scale = 1.0 / raw_recon
            mse_scale = 1.0 / raw_mse
        else:
            recon_scale = 1.0
            mse_scale = 1.0

        logger.info(f"  [SCALE] raw_recon={raw_recon:.6f}, raw_mse={raw_mse:.6f}")
        logger.info(f"  [SCALE] recon_scale={recon_scale:.2e}, mse_scale={mse_scale:.2e}")
        logger.info(f"  [SCALE] w_recon={lambda_recon * recon_scale:.4f}, w_mse={lambda_mse * mse_scale:.4f}")
        logger.info("=" * 60)

        best_corr = -float('inf')
        best_epoch = 0
        best_model_state = None

        for epoch in range(1, epochs + 1):
            self.model.train()
            finetune_optimizer.zero_grad()

            # ---- SC encode ----
            z_sc, _ = self.model.encode(None, sc_data.x, None, None, None, None, is_single_cell=True)
            one_hot = F.one_hot(y_sc, num_classes_sc).float()
            counts = one_hot.sum(0).clamp(min=1).unsqueeze(1)
            sc_centroids = (one_hot.T @ z_sc) / counts

            # ---- Loss 1: Recon ----
            # total_recon = torch.tensor(0.0, device=self.device)
            # for i in range(num_spatial):
            #     sp_cen = sp_cluster_centroids[i]
            #     K = min(sc_centroids.shape[0], sp_cen.shape[0])
            #     adj_sc = torch.sigmoid(sc_centroids[:K] @ sc_centroids[:K].T)
            #     adj_sp = torch.sigmoid(sp_cen[:K] @ sp_cen[:K].T).detach()
            #     total_recon += F.mse_loss(adj_sc, adj_sp)
            # avg_recon = total_recon / num_spatial


            # ---- Loss 1: Recon ----
            total_recon = torch.tensor(0.0, device=self.device)
            for i in range(num_spatial):
                sp_cen = sp_cluster_centroids[i]
                K = min(sc_centroids.shape[0], sp_cen.shape[0])
                
                # ✅ Add these two lines: L2 normalization to avoid sigmoid saturation
                sc_cen_norm = F.normalize(sc_centroids[:K], dim=1)
                sp_cen_norm = F.normalize(sp_cen[:K], dim=1)
                
                adj_sc = torch.sigmoid(sc_cen_norm @ sc_cen_norm.T)
                adj_sp = torch.sigmoid(sp_cen_norm @ sp_cen_norm.T).detach()
                
                total_recon += F.mse_loss(adj_sc, adj_sp)
            avg_recon = total_recon / num_spatial


            # ---- Loss 2: MSE ----
            total_mse = torch.tensor(0.0, device=self.device)
            for i in range(num_spatial):
                if use_m_for_mse:
                    src = self.model.__m__
                    tgt = spatial_targets[i]['m']
                else:
                    src = sc_centroids
                    tgt = sp_cluster_centroids[i]
                K_m = min(src.shape[0], tgt.shape[0])
                total_mse += F.mse_loss(src[:K_m], tgt[:K_m].detach())
            avg_mse = total_mse / num_spatial

            # ---- Total (auto-scaled) ----
            total_loss = (lambda_recon * recon_scale * avg_recon
                        + lambda_mse * mse_scale * avg_mse)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            finetune_optimizer.step()

            # ---- Evaluation: same Pearson upper-triangle as V1 ----
            with torch.no_grad():
                self.model.eval()
                z_sc_eval, _ = self.model.encode(
                    None, sc_data.x, None, None, None, None, is_single_cell=True
                )
                adj_sc_eval = self.model.decoder.forward_all(z_sc_eval)

                en_pred = compute_neighborhood_enrichment(
                    adj_sc_eval, sc_data.y, n_perms=n_perms, device=str(self.device)
                )

                all_pearsons = []
                all_aucs = []

                for idx in eval_indices:
                    en_gt = spatial_enrich_gt_list[idx]

                    # ---- Same Pearson upper-triangle as V1 ----
                    common_clusters = sorted(
                        set(en_gt.columns).intersection(set(en_pred.columns))
                    )
                    if len(common_clusters) >= 2:
                        mat_true = en_gt.loc[common_clusters, common_clusters].values
                        mat_pred = en_pred.loc[common_clusters, common_clusters].values
                        triu_idx = np.triu_indices(len(common_clusters), k=1)
                        vec_true = mat_true[triu_idx]
                        vec_pred = mat_pred[triu_idx]
                        from scipy.stats import pearsonr
                        p_corr, _ = pearsonr(vec_true, vec_pred)
                        if not np.isnan(p_corr):
                            all_pearsons.append(p_corr)

                    # AUC
                    try:
                        sp_eval = self.graphs[idx].to(self.device)
                        z_sp_eval, _ = self.model.encode(
                            None, sp_eval.x, None, None, None, None, is_single_cell=False
                        )
                        adj_sp_pred = self.model.decoder.forward_all(z_sp_eval)
                        auroc, _, _ = cal_auc_ap_acc(
                            1, sp_eval.test_edge_index, z_sp_eval, adj_sp_pred, sp_eval.neg_edge
                        )
                        all_aucs.append(np.mean(auroc))
                    except:
                        all_aucs.append(-1)

                avg_corr = np.mean(all_pearsons) if all_pearsons else float('nan')
                avg_auc = np.mean(all_aucs) if all_aucs else float('nan')

                s_r = lambda_recon * recon_scale * avg_recon.item()
                s_m = lambda_mse * mse_scale * avg_mse.item()
                msg = (f"[FT] Ep {epoch:03d} | "
                    f"Loss {total_loss.item():.4f} "
                    f"(R:{s_r:.4f} M:{s_m:.4f}) | "
                    f"Corr {avg_corr:.4f} | AUC {avg_auc:.4f} | "
                    f"LR {finetune_optimizer.param_groups[0]['lr']:.2e}")
                logger.info(msg)

                if not np.isnan(avg_corr):
                    scheduler.step(avg_corr)

                if avg_corr > best_corr:
                    best_corr = avg_corr
                    best_epoch = epoch
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    save_path = os.path.join(self.save_dir, f"best_finetune_model_{self.use_cluster}.pkl")
                    torch.save(best_model_state, save_path)
                    logger.info(f"  -> Best! Corr={best_corr:.4f} @ {save_path}")

                if epoch - best_epoch > patience:
                    logger.info(f"  -> Early stop ep {epoch} (best {best_epoch})")
                    break

        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        final_name = f"final_finetune_model_{self.use_cluster}.pkl"
        final_path = os.path.join(self.save_dir, final_name)
        torch.save(self.model.state_dict(), final_path)
        logger.info(f"\nDone. Best ep {best_epoch}, Corr {best_corr:.4f}")
        return best_model_state

    def finetune_unsup(self, x_sc, sp_proto, epochs=100, lr=1e-4, proto="v", eval_fn=None, eval_every=10, frozen_corr=None):
        """Simple unsupervised transfer finetune (migrate_unsup variant, the only transfer finetune after convergence).

        Freeze all parameters except alignment_model and use MSE to align the single-cell side __v__ (or __m__)
        to the frozen spatial-side prototype sp_proto. sp_proto should be obtained by encoding spatial data
        with the frozen model and detaching it.

        proto: "v" aligns __v__ (the cluster centroids the decoder uses to reconstruct adjacency; spatial
        co-localization is encoded here, recommended); "m" aligns __m__.
        Returns the trained state_dict.
        """
        self.model.encoder.activate_sc_alignment = True
        if self.model.encoder.alignment_model is None:
            self.model.encoder.alignment_model = Alignment_Model(
                input_dim=self.F_inputs, output_dim=self.F_inputs, hidden_dim=4000
            ).to(self.device)

        for pname, p in self.model.named_parameters():
            p.requires_grad = ("alignment_model" in pname)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-5)

        x_d = x_sc.to(self.device)
        sp_d = sp_proto.to(self.device)
        logger = setup_logger(self.log_dir, name="finetune")
        best_corr = -float("inf")
        best_state = None
        for epoch in range(epochs):
            self.model.train()
            self.model.encode(None, x_d, None, None, None, None, is_single_cell=True)
            sc_proto = self.model.__v__ if proto == "v" else self.model.__m__
            loss = F.mse_loss(sc_proto, sp_d)
            opt.zero_grad()
            loss.backward()
            opt.step()
            logger.info(f"[FT] Epoch {epoch + 1:03d}/{epochs} | MSE {loss.item():.6f}")

            if eval_fn is not None and (epoch + 1) % eval_every == 0:
                corr = eval_fn()
                if frozen_corr is not None:
                    logger.info(f"  -> corr = {corr:+.4f}  (frozen = {frozen_corr:+.4f})")
                else:
                    logger.info(f"  -> corr = {corr:+.4f}")
                if corr is not None and not np.isnan(corr) and corr > best_corr:
                    best_corr = corr
                    best_state = copy.deepcopy(self.model.state_dict())

        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info(f"Best corr = {best_corr:+.4f}, reloaded best model")
        return self.model.state_dict()

   

# -----------------------------------------------------------------
if __name__ == "__main__":
    raise NotImplementedError("Import TGraaspTrainer and use it in your training script.")
