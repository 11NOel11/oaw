"""Plotting utilities for experiment results.

This script contains functions to visualize training metrics stored in the
``runs/`` directory.  For example, you can plot accuracy and loss curves
across different optimizers, or compare time‑to‑target across learning
rates.  Extend these functions as needed for your analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def load_metrics(exp_dir: Path) -> Dict[str, List[float]]:
    """Load metrics from a JSON or CSV file in ``exp_dir``.

    This is a placeholder implementation; adjust it to match the format
    produced by your training loop (see ``train.py``).
    """
    metrics_file = exp_dir / "metrics.json"
    if not metrics_file.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_file}")
    with open(metrics_file, "r") as f:
        data = json.load(f)
    return data


def plot_curves(runs_dir: Path, metric: str = "val_accuracy") -> None:
    """Plot curves for a given metric across all experiments.

    Args:
        runs_dir (Path): Directory containing subdirectories for experiments.
        metric (str): Name of the metric to plot (must exist in metrics files).
    """
    exp_dirs = [d for d in runs_dir.iterdir() if d.is_dir()]
    plt.figure(figsize=(8, 5))
    for exp in exp_dirs:
        try:
            data = load_metrics(exp)
        except FileNotFoundError:
            continue
        if metric not in data:
            continue
        y = data[metric]
        x = range(len(y))
        label = exp.name
        plt.plot(x, y, label=label)
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(f"{metric} curves across experiments")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot metrics from experiments.")
    parser.add_argument("runs_dir", type=str, help="Path to the runs directory")
    parser.add_argument("--metric", type=str, default="val_accuracy",
                        help="Metric name to plot")
    args = parser.parse_args()
    plot_curves(Path(args.runs_dir), metric=args.metric)


if __name__ == "__main__":
    main()