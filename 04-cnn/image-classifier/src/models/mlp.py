"""Model 1: fully connected baseline. Flattens the image, so all spatial structure is lost."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """(N, 3, 32, 32) -> Flatten (3072) -> [Linear, ReLU, Dropout] x len(hidden) -> Linear(10)."""

    def __init__(self, hidden: tuple[int, ...] = (1024, 512), dropout: float = 0.2,
                 num_classes: int = 10, image_size: int = 32):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        d_in = 3 * image_size * image_size
        for width in hidden:
            layers += [nn.Linear(d_in, width), nn.ReLU(), nn.Dropout(dropout)]
            d_in = width
        layers.append(nn.Linear(d_in, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
