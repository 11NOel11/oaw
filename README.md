# Optimizer Research Experiment Skeleton

This repository provides a starting point for experiments comparing and combining modern optimizers such as **Muon** and **AdamW**.  It contains minimal code scaffolding for training vision models on small datasets, computing diagnostic metrics, and implementing a simple hybrid optimizer.

## Directory structure

```
oaw/
├── README.md          # this file
├── requirements.txt   # Python dependencies
├── train.py           # entry point for training experiments
├── optim/             # implementations of optimizers
│   ├── __init__.py
│   ├── adamw.py       # decoupled weight‑decay optimizer
│   ├── muon.py        # Muon optimizer for matrix parameters
│   └── ortho_adamw.py # hybrid optimizer mixing AdamW and Muon
├── models/            # model definitions or wrappers
│   ├── __init__.py
│   ├── resnet.py      # ResNet architectures using torchvision
│   └── __init__.py    # makes models a package and re‑exports model factory
├── metrics/           # diagnostic utilities
│   ├── __init__.py
│   ├── sharpness.py   # approximate Hessian eigenvalue (sharpness)
│   ├── power_iter.py  # power‑iteration helpers for spectral norms
│   ├── ortho_error.py # orthogonality error of updates
│   └── traj_pca.py    # trajectory PCA helper
└── scripts/           # scripts for running grids and plotting
    ├── run_experiment.py # driver for hyperparameter sweeps
    └── plot_results.py   # example plotting utilities
```

## Setup

Install the required dependencies in a virtual environment.  The project uses [PyTorch](https://pytorch.org/) and torchvision for models and training.  See `requirements.txt` for a minimal set of packages.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running an experiment

Use `train.py` to launch a training run.  Command‑line arguments allow you to choose a dataset, model architecture, optimizer, and hyperparameters.  For example, to train a ResNet‑18 on CIFAR‑10 with AdamW:

```bash
python oaw/train.py \
  --dataset cifar10 \
  --model resnet18 \
  --optimizer adamw \
  --batch-size 128 \
  --epochs 100 \
  --lr 0.002 \
  --weight-decay 5e-4
```

To use the Muon optimizer on the same task, specify `--optimizer muon`.  A hybrid optimizer that blends the two can be selected with `--optimizer orthoadamw` and controlled by additional flags such as `--alpha` (mixing coefficient) and `--ortho-every-k` (how often to apply orthogonalization).

Running experiments generates logs and metrics in the `runs/` directory by default.  Use the scripts under `scripts/` to perform hyperparameter sweeps and visualize results.

## Extending

This skeleton deliberately omits implementation details.  You should fill in the TODO sections of each file to suit your research needs.  In particular:

- **Optimizers**: implement the update rules in `optim/adamw.py`, `optim/muon.py` and `optim/ortho_adamw.py`.  The Muon optimizer requires computing an orthogonalized update for matrix parameters, which can be done using the Newton–Schulz method.
- **Models**: modify `models/resnet.py` or add new architectures.  The example uses torchvision’s pre‑built models, but you can define your own networks.
- **Metrics**: provide code in the `metrics/` modules to compute sharpness, spectral norms and trajectory PCA from training logs.
- **Scripts**: implement experiment loops in `scripts/run_experiment.py` to automate learning‑rate sweeps and ablation studies.  Use `scripts/plot_results.py` to visualize training curves, stability regions and metric heatmaps.

## Citation tracking

If using this scaffold in an academic project, please cite relevant literature on AdamW, Muon and hybrid optimizer design.  For example, the idea of decoupled weight decay in AdamW comes from Loshchilov & Hutter (2019), while Muon’s orthogonalized updates were introduced by researchers at MBZUAI【15†L69-L77】.  Hybrid approaches may be inspired by studies on combining momentum and adaptive methods【4†L17-L28】.