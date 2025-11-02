"""Power iteration utilities for computing spectral norms.

This module provides a helper function to estimate the largest singular value
(spectral norm) of a matrix via the power iteration method.  The spectral
norm of an update matrix can be used to assess the stability of optimizers.
"""

from __future__ import annotations

import torch


def power_iteration_matrix(mat: torch.Tensor, num_iters: int = 10) -> float:
    """Estimate the spectral norm (largest singular value) of a matrix.

    Args:
        mat (Tensor): A 2‑D tensor of shape (m, n).
        num_iters (int): Number of power iterations.  More iterations yield a
            more accurate estimate.  Default: 10.

    Returns:
        float: Approximate largest singular value of ``mat``.

    Note:
        The returned value is an estimate; for small matrices or fewer
        iterations the estimate may be crude.  Ensure ``mat`` resides on the
        same device where you perform iteration.
    """
    if mat.ndim != 2:
        raise ValueError("power_iteration_matrix expects a 2‑D tensor")
    device = mat.device
    # Initialize a random vector on the right with appropriate dimension
    b_k = torch.randn(mat.size(1), device=device)
    b_k /= b_k.norm() + 1e-8
    for _ in range(num_iters):
        # Multiply on the left: A * b
        b_k1 = mat @ b_k
        # Multiply on the right: A^T * (A * b)
        b_k1 = mat.T @ b_k1
        # Normalize
        b_k1_norm = b_k1.norm() + 1e-8
        b_k = b_k1 / b_k1_norm
    # Rayleigh quotient gives spectral norm estimate
    # Compute A * b_k to get singular vector
    Ab = mat @ b_k
    return Ab.norm().item()