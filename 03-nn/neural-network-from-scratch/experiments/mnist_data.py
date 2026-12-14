"""MNIST loading: download IDX files once, parse them with NumPy, normalize and flatten.

Only data loading uses external help (urllib for download). Training is done by nn/.
"""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request

import numpy as np

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data", "mnist")


def parse_idx_images(raw: bytes) -> np.ndarray:
    """Parse an IDX3 image file (magic 2051) into uint8 array (N, rows, cols)."""
    magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"Bad image magic number {magic}, expected 2051")
    data = np.frombuffer(raw, dtype=np.uint8, offset=16)
    if data.size != n * rows * cols:
        raise ValueError("Image file is truncated or has the wrong size")
    return data.reshape(n, rows, cols)


def parse_idx_labels(raw: bytes) -> np.ndarray:
    """Parse an IDX1 label file (magic 2049) into uint8 array (N,)."""
    magic, n = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"Bad label magic number {magic}, expected 2049")
    data = np.frombuffer(raw, dtype=np.uint8, offset=8)
    if data.size != n:
        raise ValueError("Label file is truncated or has the wrong size")
    return data


def _download(filename: str, dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, filename)
    if not os.path.exists(path):
        print(f"downloading {filename} ...")
        urllib.request.urlretrieve(MNIST_URL + filename, path)
    return path


def load_mnist_raw(data_dir: str = DATA_DIR) -> dict[str, np.ndarray]:
    """Return uint8 images (N, 28, 28) and uint8 labels (N,) for train and test, downloading if needed."""
    out = {}
    for key, filename in MNIST_FILES.items():
        path = _download(filename, data_dir)
        with gzip.open(path, "rb") as f:
            raw = f.read()
        out[key] = parse_idx_images(raw) if "images" in key else parse_idx_labels(raw)
    return out


def preprocess(images: np.ndarray) -> np.ndarray:
    """Images (N, 28, 28) or already flat (N, 784) -> float64 (N, 784) scaled to [0, 1]."""
    images = np.asarray(images)
    if images.ndim == 3:
        if images.shape[1:] != (28, 28):
            raise ValueError(f"Expected images of shape (N, 28, 28), got {images.shape}")
        flat = images.reshape(images.shape[0], 784)
    elif images.ndim == 2:
        if images.shape[1] != 784:
            raise ValueError(f"Expected 784 features, got {images.shape[1]}")
        flat = images
    else:
        raise ValueError(f"Expected 2D or 3D image array, got {images.ndim}D")
    return flat.astype(np.float64) / 255.0


def train_val_split(X: np.ndarray, y: np.ndarray, val_size: int = 10_000, seed: int = 0):
    """Hold out val_size examples from the training set (random, reproducible)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(X.shape[0])
    val_idx, train_idx = order[:val_size], order[val_size:]
    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


def load_splits(val_size: int = 10_000, seed: int = 0, data_dir: str = DATA_DIR):
    """Return X_train, X_val, X_test, y_train, y_val, y_test with X flattened to 784 and scaled to [0, 1]."""
    raw = load_mnist_raw(data_dir)
    X_all = preprocess(raw["train_images"])
    y_all = raw["train_labels"].astype(int)
    X_test = preprocess(raw["test_images"])
    y_test = raw["test_labels"].astype(int)
    X_train, X_val, y_train, y_val = train_val_split(X_all, y_all, val_size=val_size, seed=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test
