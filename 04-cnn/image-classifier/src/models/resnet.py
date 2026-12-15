"""Model 3: ResNet-18 adapted to 32x32 images.

We use torchvision's ResNet-18 (its residual blocks are the ones described in
04-cnn/architectures) and change only the parts that do not fit CIFAR-10:
- the 7x7 stride-2 stem + max pool would shrink 32x32 to 8x8 immediately, so it is
  replaced by a 3x3 stride-1 conv and the max pool is removed;
- the classifier is replaced by a 10-way linear layer.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def make_resnet18_cifar(pretrained: bool = False, num_classes: int = 10) -> nn.Module:
    """pretrained=True loads ImageNet weights for layer1-layer4. The new stem is randomly
    initialized because its shape differs from the ImageNet stem."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
