"""Hybrid optimizer combining AdamW and Muon (orthogonalized updates).

The OrthoAdamW optimizer mixes adaptive moment estimation (as in AdamW)
with orthogonalized update directions on matrix parameters (as in Muon).
This implementation follows the proposal outlined in the research plan: for
each matrix parameter, compute an AdamW update ``\hat{g}``, orthogonalize it
to obtain ``U = \hat{g} (\hat{g}^T \hat{g})^{-1/2}``, then blend these
directions using a mixing coefficient ``alpha``.

The update for a matrix weight ``W`` is:

.. math::

    \Delta W = \eta \big[(1 - \alpha) \hat{g} + \alpha\, U\big],

where ``eta`` is the learning rate.  Weight decay is applied in a decoupled
fashion (i.e. subtracting ``\eta * wd * W`` from parameters before applying
updates).

For non-matrix parameters, the optimizer reduces to AdamW.
"""

from __future__ import annotations

import torch

import math


class OrthoAdamW(torch.optim.Optimizer):
    """Implementation of the OrthoAdamW hybrid optimizer.

    Args:
        params (iterable): Iterable of parameters to optimize.
        lr (float): Learning rate.
        alpha (float): Mixing coefficient in [0, 1] controlling the balance
            between the AdamW direction and the orthogonalized direction.  If
            ``alpha = 0``, the optimizer behaves like AdamW.  If ``alpha = 1``,
            it uses the purely orthogonalized direction.
        betas (Tuple[float, float]): Coefficients for computing running averages
            of gradient and squared gradient (as in AdamW).  Default: (0.9, 0.999).
        eps (float): Term added to the denominator for numerical stability.
            Default: 1e-8.
        weight_decay (float): Decoupled weight decay factor.  Default: 0.0.
        ortho_every_k (int): Apply the orthogonalization step every ``k``
            iterations for matrix parameters.  Default: 1.
        ns_iters (int): Number of iterations used in the Newton–Schulz method
            to approximate the inverse square root.  Default: 5.

    Note:
        The Newton–Schulz approximation may require careful normalization to
        remain numerically stable; see ``_ns_inv_sqrt`` for details.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        alpha: float = 0.5,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        ortho_every_k: int = 1,
        ns_iters: int = 5,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if ortho_every_k < 1:
            raise ValueError(f"ortho_every_k must be >= 1")
        if ns_iters < 1:
            raise ValueError(f"ns_iters must be >= 1")

        defaults = dict(
            lr=lr,
            alpha=alpha,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            ortho_every_k=ortho_every_k,
            ns_iters=ns_iters,
            step=0,
        )
        super().__init__(params, defaults)

        # Initialize state for first and second moments per parameter
        for group in self.param_groups:
            group.setdefault("m", {})
            group.setdefault("v", {})

    def _ns_inv_sqrt(self, M: torch.Tensor, iters: int) -> torch.Tensor:
        """Approximate the inverse square root of a positive-definite matrix.

        Args:
            M (Tensor): square matrix to invert (C x C).
            iters (int): number of Newton–Schulz iterations.

        Returns:
            Tensor: approximate inverse square root of M.

        Note:
            To improve numerical stability, M is normalized by its Frobenius
            norm prior to iteration and re‑scaled afterwards.
        """
        # Normalize M to have unit trace to improve convergence
        tr = M.trace()
        if tr <= 0.0:
            # Fallback to identity to avoid invalid operations
            return torch.eye(M.size(0), device=M.device, dtype=M.dtype)
        Y = M / tr
        I = torch.eye(M.size(0), device=M.device, dtype=M.dtype)
        Z = torch.eye(M.size(0), device=M.device, dtype=M.dtype)
        # Newton–Schulz iteration
        for _ in range(iters):
            T = 0.5 * (3.0 * I - Z @ Y)
            Y = Y @ T
            Z = T @ Z
        # Rescale by trace factor
        inv_sqrt = Z / math.sqrt(tr)
        return inv_sqrt

    @torch.no_grad()
    def step(self, closure=None) -> None:
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            alpha = group["alpha"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            ortho_every_k = group["ortho_every_k"]
            ns_iters = group["ns_iters"]
            group["step"] += 1
            do_ortho = (group["step"] % ortho_every_k == 0)
            m_buffers = group["m"]
            v_buffers = group["v"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("OrthoAdamW does not support sparse gradients")

                # Initialize first/second moments if necessary
                if p not in m_buffers:
                    m_buffers[p] = torch.zeros_like(p)
                    v_buffers[p] = torch.zeros_like(p)

                m = m_buffers[p]
                v = v_buffers[p]

                # Decoupled weight decay
                if weight_decay != 0.0:
                    p.data.add_(p.data, alpha=-lr * weight_decay)

                # Update biased first and second moment estimates
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Compute bias-corrected moments
                bias_correction1 = 1 - beta1 ** group["step"]
                bias_correction2 = 1 - beta2 ** group["step"]
                # Avoid division by zero when computing hat terms
                denom = (v / bias_correction2).sqrt().add_(eps)
                g_hat = (m / bias_correction1) / denom

                # Determine if this is a matrix parameter
                if p.ndim == 2 and do_ortho:
                    # Orthogonalize g_hat: U = g_hat (g_hat^T g_hat)^{-1/2}
                    # Compute symmetric matrix M = g_hat^T g_hat
                    # Note: g_hat is of shape (out_dim, in_dim).  We want
                    # U to have orthonormal columns.
                    # Use Newton–Schulz to approximate the inverse square root.
                    # Add a small identity term to avoid singularity.
                    G = g_hat
                    # Compute Gram matrix (C x C) where C = in_dim
                    M = torch.matmul(G.t(), G)
                    # Add eps to diagonal for numerical stability
                    M.diagonal().add_(eps)
                    # Compute inverse square root
                    inv_sqrt = self._ns_inv_sqrt(M, ns_iters)
                    U = torch.matmul(G, inv_sqrt)
                    # Blend directions
                    blended = (1 - alpha) * g_hat + alpha * U
                    p.data.add_(blended, alpha=-lr)
                else:
                    # Standard AdamW direction for non‑matrix parameters or
                    # when orthogonalization is skipped
                    p.data.add_(g_hat, alpha=-lr)

        return loss
