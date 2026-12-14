"""Activation functions with their derivatives (NumPy only).

Each activation is a Layer-compatible module: forward(x) caches what backward needs,
backward(grad_out) returns dL/dx given dL/dy.
"""

from __future__ import annotations

import numpy as np


def sigmoid_fn(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


class Activation:
    """Base class for parameter-free activation layers."""

    def __init__(self) -> None:
        self._cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def parameters(self) -> list:
        return []

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)


class ReLU(Activation):
    """ReLU(x) = max(0, x). Derivative: 1 if x > 0 else 0."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache = x
        return np.maximum(0.0, x)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("backward called before forward")
        return grad_out * (self._cache > 0)


class Sigmoid(Activation):
    """sigma(x) = 1 / (1 + e^-x). Derivative: s (1 - s)."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        s = sigmoid_fn(x)
        self._cache = s
        return s

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("backward called before forward")
        s = self._cache
        return grad_out * s * (1.0 - s)


class Tanh(Activation):
    """tanh(x). Derivative: 1 - tanh^2(x)."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        t = np.tanh(x)
        self._cache = t
        return t

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("backward called before forward")
        return grad_out * (1.0 - self._cache ** 2)


class Softmax(Activation):
    """Row-wise softmax over the last axis.

    Backward uses the full Jacobian-vector product per row:
        dL/dx_k = s_k * (g_k - sum_j g_j s_j)
    which is exact for any upstream gradient g.
    """

    def forward(self, x: np.ndarray) -> np.ndarray:
        shifted = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(shifted)
        s = e / np.sum(e, axis=-1, keepdims=True)
        self._cache = s
        return s

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("backward called before forward")
        s = self._cache
        dot = np.sum(grad_out * s, axis=-1, keepdims=True)
        return s * (grad_out - dot)
