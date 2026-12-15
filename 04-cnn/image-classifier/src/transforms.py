"""Preprocessing shared by training, evaluation and the API.

Pipeline: uint8 image (N, 3, 32, 32) -> [train only: random crop + flip] -> float in [0, 1]
-> per-channel standardization with the CIFAR-10 training-set mean and std.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_SIZE = 32
PAD = 4
# Statistics of the CIFAR-10 training split (used by models trained from scratch).
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
# ImageNet statistics: required by torchvision ImageNet-pretrained weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STATS = {"cifar": (CIFAR_MEAN, CIFAR_STD), "imagenet": (IMAGENET_MEAN, IMAGENET_STD)}


def normalize(x_uint8: torch.Tensor, stats: str = "cifar") -> torch.Tensor:
    """uint8 (N, 3, H, W) -> float32 in [0, 1], then standardized with the chosen statistics."""
    mean_t, std_t = STATS[stats]
    mean = torch.tensor(mean_t, device=x_uint8.device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(std_t, device=x_uint8.device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x_uint8.float() / 255.0 - mean) / std


def random_crop_flip(x_uint8: torch.Tensor, pad: int = PAD) -> torch.Tensor:
    """Training augmentation, vectorized per sample.

    Zero-pad each image by `pad` pixels, take a random HxW crop (translation of up to
    `pad` pixels), and flip horizontally with probability 0.5.
    """
    n, c, h, w = x_uint8.shape
    device = x_uint8.device
    padded = F.pad(x_uint8, (pad, pad, pad, pad))
    top = torch.randint(0, 2 * pad + 1, (n,), device=device)
    left = torch.randint(0, 2 * pad + 1, (n,), device=device)
    rows = top[:, None] + torch.arange(h, device=device)        # (n, h)
    cols = left[:, None] + torch.arange(w, device=device)       # (n, w)
    n_idx = torch.arange(n, device=device)[:, None, None, None]
    c_idx = torch.arange(c, device=device)[None, :, None, None]
    out = padded[n_idx, c_idx, rows[:, None, :, None], cols[:, None, None, :]]
    flip = torch.rand(n, device=device) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(-1), out)


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL image -> uint8 tensor (1, 3, 32, 32). Non-32x32 images are resized (bilinear)."""
    img = image.convert("RGB")
    if img.size != (IMAGE_SIZE, IMAGE_SIZE):
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)                       # (H, W, 3)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)
