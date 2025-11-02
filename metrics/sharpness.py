"""Sharpness (Hessian max eigenvalue) approximation.

This module defines a helper to approximate the largest eigenvalue of the
Hessian of the loss with respect to model parameters.  Computing the
Hessian exactly is expensive, so the function relies on power iteration and
Hessian–vector products (HVPs).  The implementation provided here is a
skeleton that you can adapt to your model and loss function.

References:
    * Keskar et al., "On Large-Batch Training for Deep Learning" (ICLR 2017)
    * Zhu et al., "The Edge of Stability" (ICLR 2021)【17†L198-L205】
"""

from __future__ import annotations

from typing import Iterable

import torch


def approximate_hessian_max_eigenvalue(
    model: torch.nn.Module,
    loss_fn,
    data_iter: Iterable,
    num_iters: int = 10,
    tol: float = 1e-3,
    device: torch.device | None = None,
) -> float:
    """Approximate the largest eigenvalue of the Hessian using power iteration.

    Args:
        model (nn.Module): Model whose loss landscape is analyzed.
        loss_fn (callable): Loss function mapping model outputs and targets to
            a scalar loss.
        data_iter (iterable): An iterable that yields ``(inputs, targets)``
            tuples.  A single batch is drawn to compute the Hessian.
        num_iters (int): Number of power iterations to perform.  More
            iterations yield a more accurate estimate.  Default: 10.
        tol (float): Convergence tolerance.  If the relative change in
            estimated eigenvalue is below ``tol``, the iteration stops early.
        device (torch.device, optional): Device on which to perform
            computation.  If ``None``, uses the model's device.

    Returns:
        float: Approximate largest eigenvalue (sharpness).

    Note:
        This function is provided as a placeholder.  It does not include the
        full implementation of Hessian–vector products.  You should fill in
        the TODO sections to compute the Hessian–vector product via
        ``torch.autograd``.  See ``torch.autograd.functional.hvp`` in
        PyTorch 2.0+ or implement the double backward manually.
    """
    # Get one batch of data
    try:
        inputs, targets = next(iter(data_iter))
    except StopIteration:
        raise ValueError("data_iter must yield at least one batch")
    device = device or next(model.parameters()).device
    inputs = inputs.to(device)
    targets = targets.to(device)

    # Flatten model parameters into a single vector
    params = [p for p in model.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in params)

    # Initialize a random vector
    v = torch.randn(num_params, device=device)
    v /= v.norm() + 1e-8

    prev_eig = 0.0
    for _ in range(num_iters):
        # Compute loss
        model.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)

        # Compute gradient
        grad = torch.autograd.grad(loss, params, create_graph=True)
        grad_flat = torch.cat([g.contiguous().view(-1) for g in grad])

        # Hessian–vector product: d/dtheta (grad^T v)
        # TODO: Replace the following NotImplementedError with actual HVP code.
        raise NotImplementedError(
            "Hessian–vector product must be implemented to estimate sharpness.\n"
            "You can use torch.autograd.functional.hvp or implement manual HVP."
        )

        # Example pseudo-code:
        # hvp = torch.autograd.grad(grad_flat, params, grad_outputs=v, retain_graph=True)
        # hvp_flat = torch.cat([h.contiguous().view(-1) for h in hvp])
        # v_new = hvp_flat
        # v_new_norm = v_new.norm() + 1e-8
        # eig_estimate = v_new_norm
        # v = v_new / v_new_norm
        # if abs(eig_estimate - prev_eig) / (prev_eig + 1e-8) < tol:
        #     break
        # prev_eig = eig_estimate

    return prev_eig