"""Model factory: build_model(kind, **kwargs) is used by training, evaluation and inference."""

from __future__ import annotations

import torch.nn as nn

from .cnn import SimpleCNN
from .mlp import MLP
from .resnet import make_resnet18_cifar

MODEL_KINDS = ("mlp", "cnn", "resnet")


def build_model(kind: str, **kwargs) -> nn.Module:
    if kind == "mlp":
        return MLP(**kwargs)
    if kind == "cnn":
        return SimpleCNN(**kwargs)
    if kind == "resnet":
        return make_resnet18_cifar(**kwargs)
    raise ValueError(f"Unknown model kind {kind!r}; expected one of {MODEL_KINDS}")
