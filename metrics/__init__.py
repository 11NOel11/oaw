"""Metric utilities for optimizer experiments.

This package provides helper functions for computing diagnostic metrics such as
update spectral norms, orthogonality error, sharpness (maximum Hessian
eigenvalue) and PCA of weight trajectories.  Use these functions inside
training loops or offline analysis to better understand the behavior of
optimizers.
"""

from .sharpness import approximate_hessian_max_eigenvalue
from .power_iter import power_iteration_matrix
from .ortho_error import orthogonality_error
from .traj_pca import trajectory_pca

__all__ = [
    "approximate_hessian_max_eigenvalue",
    "power_iteration_matrix",
    "orthogonality_error",
    "trajectory_pca",
]