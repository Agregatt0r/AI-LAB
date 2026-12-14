import gzip
import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

from mnist_data import parse_idx_images, parse_idx_labels, preprocess, train_val_split  # noqa: E402


def _idx_images_bytes(images: np.ndarray) -> bytes:
    n, r, c = images.shape
    return struct.pack(">IIII", 2051, n, r, c) + images.astype(np.uint8).tobytes()


def _idx_labels_bytes(labels: np.ndarray) -> bytes:
    return struct.pack(">II", 2049, len(labels)) + labels.astype(np.uint8).tobytes()


def test_parse_idx_round_trip():
    imgs = np.arange(2 * 28 * 28, dtype=np.uint8).reshape(2, 28, 28)
    assert np.array_equal(parse_idx_images(_idx_images_bytes(imgs)), imgs)
    labels = np.array([3, 7, 1], dtype=np.uint8)
    assert np.array_equal(parse_idx_labels(_idx_labels_bytes(labels)), labels)


def test_parse_rejects_bad_magic_and_truncation():
    imgs = np.zeros((1, 28, 28), dtype=np.uint8)
    bad = struct.pack(">IIII", 1234, 1, 28, 28) + imgs.tobytes()
    with pytest.raises(ValueError):
        parse_idx_images(bad)
    truncated = _idx_images_bytes(imgs)[:-10]
    with pytest.raises(ValueError):
        parse_idx_images(truncated)
    with pytest.raises(ValueError):
        parse_idx_labels(struct.pack(">II", 2049, 5) + b"\x01")


def test_preprocess_flattens_and_scales():
    imgs = np.full((4, 28, 28), 255, dtype=np.uint8)
    out = preprocess(imgs)
    assert out.shape == (4, 784)
    assert out.dtype == np.float64
    assert np.allclose(out, 1.0)
    assert np.allclose(preprocess(np.zeros((1, 784), dtype=np.uint8)), 0.0)


def test_preprocess_rejects_wrong_shape():
    with pytest.raises(ValueError):
        preprocess(np.zeros((2, 27, 28), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess(np.zeros((2, 100), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess(np.zeros(5, dtype=np.uint8))


def test_train_val_split_is_disjoint_and_reproducible():
    X = np.arange(100).reshape(100, 1)
    y = np.arange(100)
    a = train_val_split(X, y, val_size=20, seed=3)
    b = train_val_split(X, y, val_size=20, seed=3)
    assert np.array_equal(a[1], b[1])
    assert len(a[0]) == 80 and len(a[1]) == 20
    assert set(a[0].ravel()).isdisjoint(set(a[1].ravel()))
