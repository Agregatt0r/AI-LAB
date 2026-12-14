"""Utilities: data helpers, numerical gradient checking, and training curve plotting."""

from __future__ import annotations

import numpy as np


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    if np.any((labels < 0) | (labels >= num_classes)):
        raise ValueError(f"Labels must be in [0, {num_classes - 1}]")
    out = np.zeros((labels.shape[0], num_classes))
    out[np.arange(labels.shape[0]), labels] = 1.0
    return out


def train_test_split(X, y, test_size: float = 0.2, seed: int = 0):
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")
    rng = np.random.default_rng(seed)
    order = rng.permutation(X.shape[0])
    n_test = int(round(X.shape[0] * test_size))
    test_idx, train_idx = order[:n_test], order[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def standardize(X_train: np.ndarray, *others: np.ndarray):
    """Fit mean/std on X_train only (avoids leakage) and apply to all arrays."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return [(X_train - mean) / std] + [(X - mean) / std for X in others]


def numerical_gradient(f, param: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central finite differences of scalar f() with respect to every entry of param (in place)."""
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
    for _ in it:
        idx = it.multi_index
        original = param[idx]
        param[idx] = original + h
        f_plus = f()
        param[idx] = original - h
        f_minus = f()
        param[idx] = original
        grad[idx] = (f_plus - f_minus) / (2.0 * h)
    return grad


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-12))


def plot_history(history: dict[str, list[float]], path: str, title: str = "Training") -> None:
    """Save training/validation loss curves to a PNG. Uses a non-interactive backend."""
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for key, values in history.items():
        if values:
            ax.plot(range(1, len(values) + 1), values, label=key)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
