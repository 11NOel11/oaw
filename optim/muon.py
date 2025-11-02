"""Skeleton implementation of the Muon optimizer.

Muon is an optimization algorithm introduced to accelerate training of large
deep learning models by orthogonalizing update directions for matrix
parameters.  It operates as a momentum method on matrices, but rather than
simply scaling the gradient, it orthogonalizes the update to preserve
information across dimensions.  Non-matrix parameters (e.g. biases, layer
norm scales) can still be optimized with a conventional method such as
AdamW.

This implementation provides a high-level structure of Muon without
fully detailing the orthogonalization routine.  Refer to the original
publication or source code for a complete version.
"""

from __future__ import annotations

import math
from typing import Iterable, Iterator, List, Tuple

import torch


class Muon(torch.optim.Optimizer):
    """Muon optimizer for matrix and vector parameters.

    Args:
        params (iterable): parameters to optimize (can be a list of dicts to
            specify per-parameter options).
        lr (float): learning rate.
        momentum (float): momentum coefficient (beta).  Default: 0.9.
        weight_decay (float): decoupled weight decay factor.  Default: 0.0.
        ortho_every_k (int): apply orthogonalization every ``k`` steps for
            matrix parameters.  Default: 1 (orthogonalize every update).
        ns_iters (int): number of iterations for the Newton–Schulz inverse
            square‑root approximation.  Default: 5.

    Note:
        - Matrix parameters are identified by having exactly two dimensions.
        - Non-matrix parameters are updated with a standard momentum method.
        - The code skeleton does not implement the full orthogonalization logic.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        ortho_every_k: int = 1,
        ns_iters: int = 5,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if ortho_every_k < 1:
            raise ValueError(f"ortho_every_k must be >= 1, got {ortho_every_k}")
        if ns_iters < 1:
            raise ValueError(f"ns_iters must be >= 1, got {ns_iters}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ortho_every_k=ortho_every_k,
            ns_iters=ns_iters,
        )
        super().__init__(params, defaults)

        # maintain step counts for each parameter group
        for group in self.param_groups:
            group.setdefault("step", 0)
            # momentum buffers keyed by parameter
            group.setdefault("momentum_buffer", {})

    @torch.no_grad()
    def step(self, closure=None) -> None:
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            ortho_every_k = group["ortho_every_k"]
            ns_iters = group["ns_iters"]
            group["step"] += 1
            do_ortho = (group["step"] % ortho_every_k == 0)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")

                # Initialize momentum buffer for this parameter if absent
                state = group["momentum_buffer"]
                if p not in state:
                    state[p] = torch.clone(grad).detach()
                else:
                    # momentum update
                    state[p].mul_(momentum).add_(grad, alpha=1 - momentum)

                buf = state[p]
                # decoupled weight decay
                if weight_decay != 0.0:
                    p.data.add_(p.data, alpha=-lr * weight_decay)

                # Determine if this is a matrix parameter (dim == 2)
                if p.ndim == 2 and do_ortho:
                    # Compute the orthogonalized update direction for matrices.
                    # TODO: implement Newton–Schulz inverse square‑root to
                    # orthonormalize 'buf'.  See optim/ortho_adamw.py for
                    # reference.  For now, we simply scale the buffer to unit
                    # Frobenius norm as a placeholder.
                    # Compute Frobenius norm and avoid division by zero.
                    frob_norm = buf.norm(p="fro") + 1e-8
                    direction = buf / frob_norm
                    p.data.add_(direction, alpha=-lr)
                else:
                    # Standard momentum update for non‑matrix parameters or when
                    # orthogonalization is skipped.
                    p.data.add_(buf, alpha=-lr)

        return loss
