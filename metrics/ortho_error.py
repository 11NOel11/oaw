"""Orthogonality error metric.

This module contains a function to quantify how close a matrix is to having
orthonormal columns.  Given a matrix ``U`` with shape (m, n), the
orthogonality error is defined as the Frobenius norm of ``U^T U - I_n``.
In the context of Muon or OrthoAdamW, ``U`` would be the update direction
applied to a weight matrix.  A lower value indicates that the columns of
``U`` are closer to being orthonormal.
"""

from __future__ import annotations

import torch


def orthogonality_error(U: torch.Tensor) -> float:
    """Compute the Frobenius norm of U^T U - I.

    Args:
        U (Tensor): A 2‑D tensor with shape (m, n).

    Returns:
        float: Frobenius norm of ``U^T U - I_n``.

    Note:
        The error measures the deviation of the columns of U from being
        orthonormal.  If U has full column rank and orthonormal columns,
        the error will be close to zero.  The returned value is not
        normalized by n; you may divide by ``n`` if you wish to compare
        matrices of different width.
    """
    if U.ndim != 2:
        raise ValueError("orthogonality_error expects a 2‑D tensor")
    # Compute U^T U
    gram = torch.matmul(U.T, U)
    n = U.size(1)
    # Identity matrix
    I = torch.eye(n, device=U.device, dtype=U.dtype)
    diff = gram - I
    return diff.norm(p='fro').item()