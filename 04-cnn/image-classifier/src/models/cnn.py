"""Model 2: our own VGG-style CNN for CIFAR-10.

Each stage is [Conv3x3 -> (BatchNorm) -> ReLU] x convs_per_stage followed by MaxPool2d(2).
The channel width doubles per stage. Head: Flatten -> Dropout -> Linear.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, base_width: int = 32, n_stages: int = 3, convs_per_stage: int = 2,
                 use_bn: bool = True, dropout: float = 0.3, num_classes: int = 10,
                 image_size: int = 32):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 3
        for stage in range(n_stages):
            c_out = base_width * 2 ** stage
            for _ in range(convs_per_stage):
                layers.append(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=not use_bn))
                if use_bn:
                    layers.append(nn.BatchNorm2d(c_out))
                layers.append(nn.ReLU(inplace=True))
                c_in = c_out
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        spatial = image_size // 2 ** n_stages
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in * spatial * spatial, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
