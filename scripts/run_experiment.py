"""Hyperparameter sweep driver.

This script runs multiple training experiments over a grid of hyperparameters
such as learning rate and weight decay.  Use it to benchmark different
optimizers (e.g. AdamW, Muon, OrthoAdamW) on a dataset and model of your
choice.

Example usage:

.. code-block:: bash

    python oaw/scripts/run_experiment.py \
      --dataset cifar10 \
      --model resnet18 \
      --optimizer adamw muon orthoadamw \
      --lr 0.001 0.002 0.003 \
      --weight-decay 1e-4 5e-4 \
      --alpha 0.25 0.5 0.75 \
      --ortho-every-k 1 2

The script will iterate over all combinations of the provided lists of
hyperparameters and invoke the training function in ``train.py``.  Results
can be stored in a ``runs/`` directory for later analysis.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import yaml  # optional: for logging experiment configs

# Local imports
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from train import train  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a hyperparameter grid of experiments.")
    parser.add_argument("--dataset", type=str, default="cifar10", help="Dataset name")
    parser.add_argument("--model", type=str, default="resnet18", help="Model architecture")
    parser.add_argument("--optimizer", type=str, nargs="+", default=["adamw"],
                        help="Optimizers to benchmark (e.g. adamw muon orthoadamw)")
    parser.add_argument("--lr", type=float, nargs="+", default=[1e-3], help="Learning rate grid")
    parser.add_argument("--weight-decay", type=float, nargs="+", default=[1e-4],
                        help="Weight decay grid")
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.5],
                        help="Alpha values for OrthoAdamW (mixing coefficient)")
    parser.add_argument("--ortho-every-k", type=int, nargs="+", default=[1],
                        help="Apply orthogonalization every k steps")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--output-dir", type=str, default="runs", help="Directory to save results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Cartesian product over hyperparameters
    for opt_name in args.optimizer:
        for lr, wd, alpha, k in itertools.product(args.lr, args.weight_decay, args.alpha, args.ortho_every_k):
            # Prepare experiment configuration
            config = {
                "dataset": args.dataset,
                "model": args.model,
                "optimizer": opt_name,
                "lr": lr,
                "weight_decay": wd,
                "alpha": alpha,
                "ortho_every_k": k,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
            }
            # Derive an experiment name
            exp_name = f"{opt_name}_lr{lr}_wd{wd}_a{alpha}_k{k}"
            exp_dir = output_dir / exp_name
            exp_dir.mkdir(parents=True, exist_ok=True)
            # Save config for reproducibility
            with open(exp_dir / "config.yml", "w") as f:
                yaml.dump(config, f)
            # Call the training function (to be implemented in train.py)
            train(**config, output_dir=exp_dir)


if __name__ == "__main__":
    main()