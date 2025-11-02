"""Wrappers for ResNet architectures using torchvision.

This module exposes functions to construct popular ResNet models (e.g.
ResNet‑18, ResNet‑34) with configurable number of output classes and an
optional option to load pretrained ImageNet weights.  It relies on
``torchvision.models``.  You can extend this module to include WideResNet or
other architectures as needed.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

try:
    from torchvision import models as tv_models
except ImportError:
    tv_models = None


def resnet18(num_classes: int = 10, pretrained: bool = False, **kwargs: Any) -> nn.Module:
    """Construct a ResNet‑18 model.

    Args:
        num_classes (int): Number of output classes.  Default: 10.
        pretrained (bool): If True, load ImageNet pretrained weights.
        **kwargs: Additional keyword arguments passed to ``torchvision.models.resnet18``.
    Returns:
        nn.Module: A ResNet‑18 model.
    """
    if tv_models is None:
        raise ImportError("torchvision is required to build ResNet models")
    model = tv_models.resnet18(pretrained=pretrained, **kwargs)
    # Replace the final fully‑connected layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def resnet34(num_classes: int = 10, pretrained: bool = False, **kwargs: Any) -> nn.Module:
    """Construct a ResNet‑34 model."""
    if tv_models is None:
        raise ImportError("torchvision is required to build ResNet models")
    model = tv_models.resnet34(pretrained=pretrained, **kwargs)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_model(name: str, num_classes: int = 10, pretrained: bool = False, **kwargs: Any) -> nn.Module:
    """Factory function to obtain a model by name.

    Supported names include 'resnet18' and 'resnet34'.  Extend this function
    to add additional architectures.
    """
    name = name.lower()
    if name == "resnet18":
        return resnet18(num_classes=num_classes, pretrained=pretrained, **kwargs)
    if name == "resnet34":
        return resnet34(num_classes=num_classes, pretrained=pretrained, **kwargs)
    raise ValueError(f"Unsupported model name: {name}")