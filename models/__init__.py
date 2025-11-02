"""Model factory for the oaw repository.

This package exposes convenience functions to construct supported models.
Currently supported models include ResNet‑18 and ResNet‑34.  See
``resnet.py`` for implementation details.  You can import
``get_model`` to construct a model by name without referring to
``resnet.py`` directly.
"""

from __future__ import annotations

from .resnet import get_model, resnet18, resnet34

__all__ = ["get_model", "resnet18", "resnet34"]