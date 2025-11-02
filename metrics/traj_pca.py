"""Trajectory PCA helper.

This module provides utilities for performing Principal Component Analysis (PCA)
on the weight trajectory of a neural network during training.  Flattening
parameter vectors and computing the leading principal components allows
visualization of the optimization path in a low-dimensional space.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.decomposition import PCA
import torch


def trajectory_pca(
    trajectories: List[torch.Tensor],
    n_components: int = 2,
) -> Tuple[np.ndarray, PCA]:
    """Perform PCA on a list of flattened weight vectors.

    Args:
        trajectories (List[Tensor]): A list of 1‑D tensors, each representing
            the flattened weights of a model at a particular training step.
        n_components (int): Number of principal components to compute.  Default: 2.

    Returns:
        Tuple[np.ndarray, PCA]: A tuple containing the coordinates of the
        trajectory in the PCA space (shape: [len(trajectories), n_components])
        and the fitted PCA object.

    Note:
        If ``scikit‑learn`` is not installed, you will need to install it to
        use this function.  See ``requirements.txt`` for the dependency.
    """
    if len(trajectories) == 0:
        raise ValueError("trajectories must contain at least one tensor")
    # Convert list of tensors to a 2‑D NumPy array
    data = np.stack([t.detach().cpu().numpy() for t in trajectories], axis=0)
    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(data)
    return coords, pca