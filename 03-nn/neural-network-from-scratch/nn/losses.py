"""Loss functions with gradients w.r.t. predictions (NumPy only).

Each loss exposes:
    forward(pred, target) -> scalar loss (mean over batch)
    backward()            -> dL/dpred with the same shape as pred
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-15


class MSELoss:
    """L = mean((p - y)^2) over all elements. dL/dp = 2 (p - y) / size."""

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
        self._pred, self._target = pred, target
        return float(np.mean((pred - target) ** 2))

    def backward(self) -> np.ndarray:
        return 2.0 * (self._pred - self._target) / self._pred.size


class BCELoss:
    """Binary cross-entropy on probabilities p in (0, 1).

    L = -mean(y log p + (1-y) log(1-p)). dL/dp = (p - y) / (p (1-p)) / size.
    Probabilities are clipped to [eps, 1-eps] for numerical safety.
    """

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
        p = np.clip(pred, _EPS, 1.0 - _EPS)
        self._pred, self._target = p, target
        return float(-np.mean(target * np.log(p) + (1.0 - target) * np.log(1.0 - p)))

    def backward(self) -> np.ndarray:
        p, y = self._pred, self._target
        return (p - y) / (p * (1.0 - p)) / p.size


class CrossEntropyLoss:
    """Categorical cross-entropy on raw logits, with softmax fused in.

    Input: logits (N, K). Target: integer class labels (N,) or one-hot (N, K).
    L = -mean_i log softmax(z_i)[y_i].  dL/dz = (softmax(z) - onehot(y)) / N.
    Fusing softmax with the loss is numerically stable and gives the simple gradient.
    """

    def forward(self, logits: np.ndarray, target: np.ndarray) -> float:
        if logits.ndim != 2:
            raise ValueError(f"Logits must be 2D (N, K), got shape {logits.shape}")
        n, k = logits.shape
        y = self._to_index(target, n, k)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        self._probs = np.exp(log_probs)
        self._y = y
        return float(-np.mean(log_probs[np.arange(n), y]))

    def backward(self) -> np.ndarray:
        n = self._probs.shape[0]
        grad = self._probs.copy()
        grad[np.arange(n), self._y] -= 1.0
        return grad / n

    @staticmethod
    def _to_index(target: np.ndarray, n: int, k: int) -> np.ndarray:
        if target.ndim == 2:
            if target.shape != (n, k):
                raise ValueError(f"One-hot target must have shape {(n, k)}, got {target.shape}")
            return np.argmax(target, axis=1)
        if target.shape != (n,):
            raise ValueError(f"Label target must have shape {(n,)}, got {target.shape}")
        y = target.astype(int)
        if np.any((y < 0) | (y >= k)):
            raise ValueError(f"Labels must be in [0, {k - 1}]")
        return y
