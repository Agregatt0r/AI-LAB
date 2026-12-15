# Practice: image representation, tensors, normalization, and a dataset check.
# Run: python practice.py            (synthetic image only)
#      python practice.py --cifar    (also downloads CIFAR-10 and checks it)

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def make_synthetic_rgb(h: int = 32, w: int = 32) -> np.ndarray:
    """uint8 image (H, W, 3): red horizontal gradient, green square, blue top band."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    img[8:24, 8:24, 1] = 255
    img[:4, :, 2] = 200
    return img


def to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma: Y = 0.299 R + 0.587 G + 0.114 B."""
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return rgb.astype(np.float32) @ weights


def normalize_01(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def standardize(img01: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Per-channel standardization for HWC images (mean/std broadcast over the last axis)."""
    return (img01 - mean) / std


def hwc_to_chw(img: np.ndarray) -> np.ndarray:
    return np.transpose(img, (2, 0, 1))


def describe(name: str, arr: np.ndarray) -> None:
    print(f"{name:<22} shape={str(arr.shape):<16} dtype={str(arr.dtype):<8} "
          f"min={arr.min():8.3f} max={arr.max():8.3f} mean={arr.mean():8.3f}")


def synthetic_demo() -> None:
    print("=== 1. Synthetic RGB image ===")
    rgb = make_synthetic_rgb()
    describe("rgb (HWC, uint8)", rgb)
    print("pixel (0,0)  =", rgb[0, 0], "  (R, G, B)")
    print("pixel (10,10)=", rgb[10, 10], "  (inside green square)")

    print("\n=== 2. Grayscale ===")
    gray = to_grayscale(rgb)
    describe("gray (HW, float)", gray)
    manual = 0.299 * 200 + 0.587 * 100 + 0.114 * 50
    print(f"Manual check, (200,100,50) -> {manual:.1f}")
    assert abs(manual - 124.2) < 1e-6

    print("\n=== 3. Normalization and layout ===")
    x01 = normalize_01(rgb)
    x_std = standardize(x01, CIFAR_MEAN, CIFAR_STD)
    describe("scaled to [0,1]", x01)
    describe("standardized", x_std)
    chw = hwc_to_chw(x_std)
    describe("CHW (PyTorch layout)", chw)
    assert chw.shape == (3, 32, 32)

    print("\n=== 4. Flatten for an MLP ===")
    vec = chw.reshape(-1)
    print(f"vector length = 3 x 32 x 32 = {vec.shape[0]}")
    dense_params = vec.shape[0] * 1000 + 1000
    print(f"Dense layer 3072 -> 1000 parameters: {dense_params:,}")

    os.makedirs(RESULTS, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB uint8 (HWC)")
    axes[1].imshow(gray, cmap="gray")
    axes[1].set_title("Grayscale (H, W)")
    axes[2].imshow(rgb[:, :, 1], cmap="gray")
    axes[2].set_title("Green channel only")
    axes[3].imshow(np.clip(x_std * CIFAR_STD + CIFAR_MEAN, 0, 1))
    axes[3].set_title("Standardized, inverted for display")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(RESULTS, "synthetic_image.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


def check_cifar() -> None:
    import torch
    import torchvision
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("\n=== 5. CIFAR-10 dataset check ===")
    train = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True)
    images = np.asarray(train.data)           # (50000, 32, 32, 3) uint8
    labels = np.asarray(train.targets)        # (50000,)
    classes = train.classes
    print("images:", images.shape, images.dtype, "labels:", labels.shape)

    counts = np.bincount(labels, minlength=len(classes))
    for name, c in zip(classes, counts):
        print(f"  {name:<12} {c}")
    print("class balance (max/min):", counts.max() / counts.min())

    x = images.astype(np.float32) / 255.0
    print("per-channel mean:", x.mean(axis=(0, 1, 2)).round(4), "(expected ~ CIFAR_MEAN)")
    print("per-channel std :", x.std(axis=(0, 1, 2)).round(4), "(expected ~ CIFAR_STD)")

    # Data-quality flags: nearly constant images can be corrupted or blank.
    per_image_std = x.reshape(len(x), -1).std(axis=1)
    suspicious = np.where(per_image_std < 0.01)[0]
    print(f"suspicious (almost constant) images: {len(suspicious)}")
    print("first suspicious indices:", suspicious[:10].tolist())

    # Visual inspection: 4 examples per class.
    fig, axes = plt.subplots(10, 6, figsize=(7, 13))
    rng = np.random.default_rng(0)
    for c in range(10):
        idx = rng.choice(np.where(labels == c)[0], size=5, replace=False)
        axes[c, 0].text(0.0, 0.5, classes[c], fontsize=9, va="center")
        axes[c, 0].axis("off")
        for j, i in enumerate(idx):
            axes[c, j + 1].imshow(images[i])
            axes[c, j + 1].axis("off")
    fig.tight_layout()
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "cifar10_samples.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    synthetic_demo()
    if "--cifar" in sys.argv:
        check_cifar()
    print("\ncv-fundamentals practice finished.")
