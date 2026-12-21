"""SGWTConv_fast: a mathematically equivalent, faster implementation of SGWTConv."""

from typing import Optional

import torch
from torch import Tensor

from torch_geometric.typing import OptTensor

from .SGWTConv import SGWTConv


class SGWTConvFast(SGWTConv):
    """A mathematically equivalent implementation of :class:`SGWTConv` that avoids the O(n^3) dense matrix multiply.

    Parameters, attributes, and state_dict structure are identical to the parent, so they can be used interchangeably.
    """

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: OptTensor = None,
        batch: OptTensor = None,
        lambda_max: OptTensor = None,
    ) -> Tensor:
        # __norm__ reuses the parent directly, keeping normalization logic identical
        edge_index, norm, lambda_max, _ = self.__norm__(
            edge_index,
            x.size(self.node_dim),
            edge_weight,
            self.normalization,
            lambda_max,
            dtype=x.dtype,
            batch=batch,
        )

        # When batch is not empty, lambda_max is a per-node vector; mixing two batches
        # in one sparse multiply cannot be expressed directly. This is rare (pretrain/
        # finetune here both pass batch=None); for exactness, fall back to the dense parent.
        if batch is not None and lambda_max.numel() > 1:
            return super().forward(x, edge_index, edge_weight, batch, lambda_max)

        n = x.size(0)

        # S = (edge_index, norm): __norm__ has already folded the self-loop -1 into norm,
        # so to_dense_adj(edge_index, edge_attr=norm) == the dense L.
        S = torch.sparse_coo_tensor(
            edge_index, norm, (n, n), device=x.device, dtype=x.dtype
        ).coalesce()

        lam = lambda_max
        if not torch.is_tensor(lam):
            lam = torch.tensor(lam, dtype=x.dtype, device=x.device)

        # Â @ v == (2 / lambda_max) * (S @ v) - v
        two_over_lam = 2.0 / lam

        def A_hat_mul(v: Tensor) -> Tensor:
            return two_over_lam * torch.sparse.mm(S, v) - v

        # Chebyshev three-term recurrence applied directly to x
        Tx_0 = x
        Wx = self.lins[0](Tx_0)

        if len(self.lins) > 1:
            Tx_1 = A_hat_mul(x)
            Wx = Wx + self.lins[1](Tx_1)

            for lin in self.lins[2:]:
                Tx_2 = 2.0 * A_hat_mul(Tx_1) - Tx_0
                Wx = Wx + lin(Tx_2)
                Tx_0, Tx_1 = Tx_1, Tx_2

        if self.bias is not None:
            Wx = Wx + self.bias

        return Wx


def to_fast_sgwt(model: torch.nn.Module) -> torch.nn.Module:
    """Replace all :class:`SGWTConv` in the model with :class:`SGWTConvFast` in place.

    Only ``__class__`` is changed and no parameter tensors are touched, so ``state_dict``
    is fully unchanged: existing checkpoints are unaffected, and re-saving after loading
    is unaffected too.

    Usage::

        from tgraasp.SGWTConv_fast import to_fast_sgwt
        model = to_fast_sgwt(model)      # one line; training then uses the fast path

    Returns:
        The same model object (modified in place and returned, for chaining).
    """
    from .SGWTConv import SGWTConv

    swapped = 0
    for module in model.modules():
        # Only swap instances that are exactly the parent class; skip existing SGWTConvFast
        if type(module) is SGWTConv:
            module.__class__ = SGWTConvFast
            swapped += 1
    if swapped:
        print(f"[to_fast_sgwt] replaced {swapped} SGWTConv with SGWTConvFast")
    return model


# Convenient for wholesale replacement like `from tgraasp.SGWTConv_fast import SGWTConvFast as SGWTConv`
SGWTConvOptimized = SGWTConvFast

__all__ = ["SGWTConvFast", "SGWTConvOptimized", "to_fast_sgwt"]
