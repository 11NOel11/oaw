"""Implementation of the AdamW optimizer.

This is a thin wrapper around ``torch.optim.AdamW`` that provides a consistent interface
with other optimizers in this repository.  It implements decoupled weight decay,
as introduced by Loshchilov and Hutter (2019), to improve generalization performance.

Example:

.. code-block:: python

    from oaw.optim import AdamW
    optimizer = AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    for loss in losses:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

"""

from __future__ import annotations

import torch


class AdamW(torch.optim.Optimizer):
    """Decoupled weight decay extension of Adam.

    This implementation wraps the built‑in :class:`torch.optim.AdamW` to expose
    a consistent API.  All arguments are passed directly to the underlying
    optimizer.

    Args:
        params (iterable): Iterable of parameters to optimize.
        lr (float): Learning rate.  Default: 1e-3.
        betas (Tuple[float, float]): Coefficients used for computing running
            averages of gradient and its square.  Default: (0.9, 0.999).
        eps (float): Term added to the denominator for numerical stability.
            Default: 1e-8.
        weight_decay (float): Weight decay (L2 penalty) coefficient.  Note that
            weight decay is applied in a decoupled manner (not through the
            gradient).  Default: 0.0.
        **kwargs: Additional keyword arguments passed to
            :class:`torch.optim.AdamW`.

    Note:
        For custom training loops, call :meth:`zero_grad` to clear gradients
        before each backward pass, and then :meth:`step` to update parameters.
    """

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, **kwargs) -> None:
        # Delegate to the underlying PyTorch implementation for efficiency.
        self._optimizer = torch.optim.AdamW(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            **kwargs,
        )

    def state_dict(self):
        """Return the state of the underlying optimizer."""
        return self._optimizer.state_dict()

    def load_state_dict(self, state_dict) -> None:
        """Load the optimizer state."""
        self._optimizer.load_state_dict(state_dict)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients of all optimized parameters."""
        self._optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None) -> None:
        """Perform a single optimization step.

        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.  See :class:`torch.optim.Optimizer`.
        """
        self._optimizer.step(closure)
