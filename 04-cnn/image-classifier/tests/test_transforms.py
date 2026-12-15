"""Preprocessing and augmentation tests. Uses synthetic tensors and images only."""

import numpy as np
import pytest
import torch
from PIL import Image

from src.transforms import CIFAR_MEAN, CIFAR_STD, normalize, pil_to_tensor, random_crop_flip


def test_normalize_maps_mean_pixel_to_zero():
    mean_pixel = torch.tensor(np.round(np.array(CIFAR_MEAN) * 255).astype(np.uint8))
    x = mean_pixel.view(1, 3, 1, 1).expand(1, 3, 32, 32).contiguous()
    out = normalize(x)
    assert out.abs().max().item() < 0.01


def test_normalize_output_range_for_extremes():
    x = torch.stack([torch.zeros(3, 32, 32), torch.full((3, 32, 32), 255.0)]).to(torch.uint8)
    out = normalize(x)
    assert torch.isclose(out[0, 0, 0, 0], torch.tensor(-CIFAR_MEAN[0] / CIFAR_STD[0]), atol=1e-5)
    expected_max_blue = (1.0 - CIFAR_MEAN[2]) / CIFAR_STD[2]
    assert out[1, 2].max().item() == pytest.approx(expected_max_blue, rel=1e-4)


def test_random_crop_flip_keeps_shape_and_dtype():
    x = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    out = random_crop_flip(x)
    assert out.shape == x.shape
    assert out.dtype == torch.uint8


def test_random_crop_flip_pixels_come_from_the_image_or_padding():
    torch.manual_seed(0)
    x = torch.full((4, 3, 32, 32), 200, dtype=torch.uint8)
    out = random_crop_flip(x)
    values = set(torch.unique(out).tolist())
    assert values <= {0, 200}  # zero padding or original pixels only


def test_random_crop_flip_with_zero_shift_and_no_flip_is_identity(monkeypatch):
    x = torch.arange(3 * 32 * 32, dtype=torch.int64).remainder(256).to(torch.uint8).view(1, 3, 32, 32)
    monkeypatch.setattr(torch, "randint", lambda low, high, size, device=None: torch.full(size, 4, dtype=torch.long, device=device))
    monkeypatch.setattr(torch, "rand", lambda n, device=None: torch.ones(n, device=device))
    out = random_crop_flip(x, pad=4)
    assert torch.equal(out, x)


def test_pil_to_tensor_resizes_and_uses_chw_layout():
    img = Image.new("RGB", (100, 60), color=(10, 20, 30))
    t = pil_to_tensor(img)
    assert t.shape == (1, 3, 32, 32)
    assert t.dtype == torch.uint8
    assert tuple(t[0, :, 0, 0].tolist()) == (10, 20, 30)
