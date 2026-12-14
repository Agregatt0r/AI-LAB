"""Layers: Linear (fully connected) with manual backpropagation (NumPy only)."""

from __future__ import annotations

import numpy as np

from nn.initializers import get_initializer


class Linear:
    """Fully connected layer: Z = X W + b.

    Shapes:
        X: (N, in_features)
        W: (in_features, out_features)
        b: (out_features,)
        Z: (N, out_features)

    Gradients are stored on the layer after backward():
        dW = X^T G,   db = sum_rows(G),   dX = G W^T
    where G = dL/dZ is the upstream gradient.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init: str = "he",
        seed: int | None = None,
    ) -> None:
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        rng = np.random.default_rng(seed)
        self.in_features = in_features
        self.out_features = out_features
        self.W = get_initializer(init)(in_features, out_features, rng)
        self.b = np.zeros(out_features)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._X: np.ndarray | None = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        if X.ndim != 2:
            raise ValueError(f"Expected 2D input (N, {self.in_features}), got shape {X.shape}")
        if X.shape[1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} features, got {X.shape[1]}")
        self._X = X
        return X @ self.W + self.b

    def backward(self, G: np.ndarray) -> np.ndarray:
        if self._X is None:
            raise RuntimeError("backward called before forward")
        expected = (self._X.shape[0], self.out_features)
        if G.shape != expected:
            raise ValueError(f"Upstream gradient must have shape {expected}, got {G.shape}")
        self.dW = self._X.T @ G
        self.db = G.sum(axis=0)
        return G @ self.W.T

    def parameters(self) -> list:
        return [self.W, self.b]

    def gradients(self) -> list:
        return [self.dW, self.db]

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)
