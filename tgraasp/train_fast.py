"""train_fast: an accelerated TGraaspTrainer (only pretrain overridden)."""

import os
import time

import numpy as np
import torch
from torch.optim import Adam
from torch.nn.utils import clip_grad_value_
from sklearn.metrics import adjusted_rand_score, accuracy_score, normalized_mutual_info_score

from .train import TGraaspTrainer, setup_logger
from .utils import cal_auc_ap_acc
from .CustomFunc import onehot_to_label
from .SGWTConv_fast import to_fast_sgwt


class TGraaspTrainerFast(TGraaspTrainer):
    """Removes only the constant/hotspot overhead of pretrain; default training semantics match the original."""

    def __init__(self, *args, eval_every: int = 1, use_fast_sgwt: bool = True,
                 reuse_disc_optimizer: bool = False, **kwargs):
        """
        Args:
            eval_every: Run a full evaluation (including AUC and best-model selection)
                        every N epochs. ``1`` matches the original.
            use_fast_sgwt: Whether to replace SGWTConv in the encoder with a
                           mathematically equivalent fast implementation. This is the main speedup source, on by default.
            reuse_disc_optimizer: Whether to reuse the discriminator optimizer (see module docstring).
                                  **Defaults to False**, keeping results bit-identical to the original.
        """
        super().__init__(*args, **kwargs)
        self.eval_every = max(1, int(eval_every))
        self.reuse_disc_optimizer = reuse_disc_optimizer
        if use_fast_sgwt:
            to_fast_sgwt(self.model.encoder)

    def pretrain(self):
        logger = setup_logger(self.log_dir, name="pretrain")
        l2_lambda = 0.001

        best_auc = -float('inf')
        best_epoch = 0

        logger.info("=" * 60)
        logger.info("  Start Pretrain  (fast)")
        if self.eval_every > 1:
            logger.info(f"  eval_every={self.eval_every} -> select the best model only on evaluated epochs")
        if self.reuse_disc_optimizer:
            logger.info("  ⚠️ reuse_disc_optimizer=True -> training dynamics differ from the original")
        logger.info("=" * 60)

        # Reuse only when explicitly enabled; otherwise rebuild in place to stay bit-identical
        disc_optimizer = (Adam(self.model.discriminator.parameters(), lr=1e-4)
                          if self.reuse_disc_optimizer else None)

        for epoch in range(1, self.pretrain_epochs + 1):
            t0 = time.time()
            running_loss = 0.0
            for data in self.loader:
                self.model.train()
                data = data.to(self.device)
                z, _ = self.model.encode(None, data.x, None, None, None, None)
                w = self.model.__u__
                cl = w.cpu().softmax(dim=-1)
                for _ in range(5):
                    self.model.discriminator.train()
                    if disc_optimizer is None:
                        disc_optimizer_i = Adam(
                            self.model.discriminator.parameters(), lr=1e-4)
                    else:
                        disc_optimizer_i = disc_optimizer
                    disc_optimizer_i.zero_grad()
                    disc_loss = self.model.discriminator_loss(z, None, None)
                    disc_loss.backward(retain_graph=True)
                    disc_optimizer_i.step()

                loss = 0
                loss = loss + self.model.reg_loss(z, None, None)
                loss = loss + 10 * self.model.recon_loss(z, data.pos_edge, data.train_edge_index,
                                                          data.test_edge_index, None)
                if self.use_cluster == "y":
                    loss = loss + self.model.cluster_loss(None, data.y)
                else:  # "noy"
                    loss = loss + self.model.cluster_loss(None, None)
                loss = loss + (1 / data.num_nodes) * self.model.kl_loss()

                # L2 regularization: same semantics as the original (sum the 2-norm of each parameter, skipping bias).
                # The original accumulates scalar tensors one by one in a Python loop (dozens of kernel launches on GPU);
                # here a single stack().sum() achieves the numerically equivalent result.
                norms = [p.norm(p=2) for name, p in self.model.encoder.named_parameters()
                         if 'bias' not in name]
                l2_regularization = (torch.stack(norms).sum() if norms
                                     else torch.zeros((), device=self.device))
                loss = loss + l2_lambda * l2_regularization

                self.optimizer.zero_grad()
                loss.backward()
                clip_grad_value_(self.model.encoder.parameters(), 0.1)
                self.optimizer.step()
                running_loss += loss.item()

            # ---- Evaluation ----
            if epoch % self.eval_every == 0:
                with torch.no_grad():
                    self.model.eval()
                    data = self.graphs[0].to(self.device)
                    z, _ = self.model.encode(None, data.x, None, None, None, None)
                    w = self.model.__u__
                    cl = w.cpu().softmax(dim=-1)
                    ari1 = adjusted_rand_score(
                        onehot_to_label(cl.t()).values.reshape(-1), data.y.cpu())
                    acc1 = accuracy_score(
                        data.y.cpu(), onehot_to_label(cl.t()).values.reshape(-1))
                    nmi1 = normalized_mutual_info_score(
                        data.y.cpu(), onehot_to_label(cl.t()).values.reshape(-1))
                    adj = self.model.decoder.forward_all(z)
                    auroc1, ap_score1, acc_score1 = cal_auc_ap_acc(
                        1, data.test_edge_index, z, adj, data.neg_edge)
                    auc = np.mean(auroc1)
                    ap = np.mean(ap_score1)
                    acc = np.mean(acc_score1)

                    msg = (f"[Pretrain] Epoch {epoch:03d} | Loss {running_loss:.4f} | "
                           f"ARI {ari1:.3f} | ACC {acc1:.3f} | NMI {nmi1:.3f} | "
                           f"AUC {auc:.3f} | AP {ap:.3f} | ACC1 {acc:.3f} | "
                           f"{time.time()-t0:.1f}s/ep")
                    logger.info(msg)

                    if auc > best_auc:
                        best_auc = auc
                        best_epoch = epoch
                        save_path = os.path.join(
                            self.save_dir, f"best_pretrain_model_{self.use_cluster}.pkl")
                        torch.save(self.model.state_dict(), save_path)
                        logger.info(
                            f"  -> New best pretrain! AUC={best_auc:.4f}, saved to {save_path}")
            else:
                logger.info(f"[Pretrain] Epoch {epoch:03d} | Loss {running_loss:.4f} | "
                            f"{time.time()-t0:.1f}s/ep  (skip eval)")

        final_path = os.path.join(self.save_dir, f"final_pretrain_model_{self.use_cluster}.pkl")
        torch.save(self.model.state_dict(), final_path)
        logger.info(f"\nPretrain complete. Best epoch: {best_epoch}, Best AUC: {best_auc:.4f}")
        logger.info(f"Final model saved to {final_path}")


__all__ = ["TGraaspTrainerFast"]
