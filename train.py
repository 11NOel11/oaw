"""Training entry point.

This module defines a generic training function for supervised learning
experiments with different optimizers.  It is designed to be called from
``scripts/run_experiment.py`` but can also be run standalone.  The function
handles dataset loading, model construction, optimizer selection, training
loop, validation, and metric logging.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data

try:
    from torchvision import datasets, transforms
except ImportError:
    datasets = None  # type: ignore
    transforms = None  # type: ignore

# Local imports
from oaw.optim import AdamW, Muon, OrthoAdamW
from oaw.models.resnet import get_model
from oaw.metrics import power_iteration_matrix, orthogonality_error


def get_data_loaders(
    dataset: str,
    batch_size: int,
    num_workers: int = 2,
) -> Tuple[data.DataLoader, data.DataLoader, int]:
    """Return training and validation loaders and number of classes.

    Args:
        dataset (str): Name of the dataset ('cifar10' or 'cifar100').
        batch_size (int): Batch size for the loaders.
        num_workers (int): Number of worker processes for data loading.

    Returns:
        Tuple[DataLoader, DataLoader, int]: train_loader, val_loader, num_classes
    """
    if datasets is None or transforms is None:
        raise ImportError("torchvision is required for dataset loading")
    dataset = dataset.lower()
    if dataset == "cifar10":
        num_classes = 10
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
        test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    elif dataset == "cifar100":
        num_classes = 100
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        train_set = datasets.CIFAR100(root="./data", train=True, download=True, transform=transform_train)
        test_set = datasets.CIFAR100(root="./data", train=False, download=True, transform=transform_test)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    train_loader = data.DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                   num_workers=num_workers, pin_memory=True)
    test_loader = data.DataLoader(test_set, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader, num_classes


def select_optimizer(name: str, parameters, **kwargs) -> optim.Optimizer:
    """Return an optimizer instance given its name and parameters.

    Args:
        name (str): Name of the optimizer ('adamw', 'muon', 'orthoadamw').
        parameters (iterable): Model parameters to optimize.
        **kwargs: Additional keyword arguments passed to the optimizer constructor.

    Returns:
        torch.optim.Optimizer: Instantiated optimizer.
    """
    name = name.lower()
    if name == "adamw":
        return AdamW(parameters, **kwargs)
    if name == "muon":
        # Muon uses 'momentum' instead of betas; pass through kwargs
        return Muon(parameters, **kwargs)
    if name == "orthoadamw":
        return OrthoAdamW(parameters, **kwargs)
    raise ValueError(f"Unsupported optimizer: {name}")


def train_one_epoch(
    model: nn.Module,
    optimizer: optim.Optimizer,
    data_loader: data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    log_update_norm: bool = False,
) -> Tuple[float, float]:
    """Train the model for one epoch.

    Args:
        model: Model to train.
        optimizer: Optimizer instance.
        data_loader: Training data loader.
        criterion: Loss function.
        device: Device on which computation happens.
        log_update_norm: Whether to compute and log update spectral norms and orthogonality.

    Returns:
        Tuple[float, float]: Average training loss and accuracy.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        # Example of computing update norms: skip heavy operations for speed
        if log_update_norm:
            # For demonstration, compute update norms of first layer only
            for name, param in model.named_parameters():
                if param.ndim == 2:  # matrix parameter
                    # We don't have direct access to the update matrix; this is a placeholder
                    # You may register a hook or compute param.data - param_prev to get updates
                    pass
            # Note: Use oaw.metrics.power_iteration_matrix and orthogonality_error here
    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(
    model: nn.Module,
    data_loader: data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate the model on a validation or test set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def train(
    dataset: str,
    model: str,
    optimizer: str,
    lr: float,
    weight_decay: float,
    alpha: float = 0.5,
    ortho_every_k: int = 1,
    momentum: float = 0.9,
    betas=(0.9, 0.999),
    epochs: int = 100,
    batch_size: int = 128,
    output_dir: str | Path = "runs",
) -> Dict[str, float]:
    """Top-level training function called by run_experiment.

    Args:
        dataset (str): Dataset name.
        model (str): Model architecture name.
        optimizer (str): Optimizer name ('adamw', 'muon', 'orthoadamw').
        lr (float): Learning rate.
        weight_decay (float): Weight decay coefficient.
        alpha (float): Mixing coefficient for OrthoAdamW.
        ortho_every_k (int): Frequency of orthogonalization for Muon/OrthoAdamW.
        momentum (float): Momentum coefficient for Muon.
        betas (tuple): Beta coefficients for AdamW/OrthoAdamW.
        epochs (int): Number of training epochs.
        batch_size (int): Batch size.
        output_dir (str or Path): Directory to save logs and metrics.

    Returns:
        Dict[str, float]: A dictionary of final metrics (e.g. best accuracy).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, num_classes = get_data_loaders(dataset, batch_size)
    net = get_model(model, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()

    # Optimizer-specific arguments
    opt_kwargs = {"lr": lr, "weight_decay": weight_decay}
    if optimizer.lower() == "muon":
        opt_kwargs.update({"momentum": momentum, "ortho_every_k": ortho_every_k})
    elif optimizer.lower() == "orthoadamw":
        opt_kwargs.update({
            "alpha": alpha,
            "betas": betas,
            "ortho_every_k": ortho_every_k,
        })
    else:
        opt_kwargs.update({"betas": betas})
    opt = select_optimizer(optimizer, net.parameters(), **opt_kwargs)

    # Metrics history
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "epoch_time": [],
    }

    best_acc = 0.0
    start_time = time.perf_counter()
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(net, opt, train_loader, criterion, device)
        val_loss, val_acc = evaluate(net, val_loader, criterion, device)
        epoch_end = time.perf_counter()
        epoch_duration = epoch_end - epoch_start

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        history["epoch_time"].append(epoch_duration)

        if val_acc > best_acc:
            best_acc = val_acc

        # Print summary every 10 epochs or last epoch
        if (epoch + 1) % max(1, epochs // 10) == 0 or (epoch + 1) == epochs:
            print(f"Epoch {epoch+1}/{epochs}: "
                  f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
                  f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, "
                  f"time={epoch_duration:.2f}s")

    total_time = time.perf_counter() - start_time
    print(f"Training completed in {total_time/60:.2f} min. Best val_acc={best_acc:.4f}.")

    # Save metrics to file
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(history, f)

    return {"best_val_accuracy": best_acc, "total_time": total_time}


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a model with a specified optimizer.")
    parser.add_argument("--dataset", type=str, default="cifar10", help="Dataset to use")
    parser.add_argument("--model", type=str, default="resnet18", help="Model architecture")
    parser.add_argument("--optimizer", type=str, default="adamw", help="Optimizer name")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="Weight decay")
    parser.add_argument("--alpha", type=float, default=0.5, help="Mixing coefficient for OrthoAdamW")
    parser.add_argument("--ortho-every-k", type=int, default=1, help="Frequency of orthogonalization")
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum for Muon")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--output-dir", type=str, default="runs/default", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_cli()
    train(
        dataset=args.dataset,
        model=args.model,
        optimizer=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        alpha=args.alpha,
        ortho_every_k=args.ortho_every_k,
        momentum=args.momentum,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()