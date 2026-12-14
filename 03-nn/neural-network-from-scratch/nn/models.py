"""Sequential model, training loop, prediction, evaluation, and save/load (NumPy only)."""

from __future__ import annotations

import os
from typing import Callable

import numpy as np

from nn.layers import Linear


class Sequential:
    """Ordered container of layers. Each layer implements forward(), backward(), parameters(), gradients()."""

    def __init__(self, *layers) -> None:
        if not layers:
            raise ValueError("Sequential needs at least one layer")
        self.layers = list(layers)
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    # --- core computation ---------------------------------------------------
    def forward(self, X: np.ndarray) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad: np.ndarray) -> None:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def parameters(self) -> list[np.ndarray]:
        return [p for layer in self.layers for p in layer.parameters()]

    def gradients(self) -> list[np.ndarray]:
        grads: list[np.ndarray] = []
        for layer in self.layers:
            if hasattr(layer, "gradients"):
                grads.extend(layer.gradients())
        return grads

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    # --- training -----------------------------------------------------------
    def _train_step(self, Xb, yb, loss_fn, optimizer) -> float:
        pred = self.forward(Xb)
        loss = loss_fn.forward(pred, yb)
        self.backward(loss_fn.backward())
        optimizer.step(self.parameters(), self.gradients())
        return loss

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        loss_fn,
        optimizer,
        epochs: int = 10,
        batch_size: int | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        seed: int | None = 0,
        verbose: bool = False,
    ) -> dict[str, list[float]]:
        """Mini-batch training. batch_size=None uses the full batch (batch GD)."""
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X and y must have the same number of rows: {X.shape[0]} vs {y.shape[0]}")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        bs = n if batch_size is None else batch_size
        if bs <= 0:
            raise ValueError("batch_size must be positive")

        for epoch in range(epochs):
            order = rng.permutation(n)
            epoch_loss, seen = 0.0, 0
            for start in range(0, n, bs):
                idx = order[start:start + bs]
                loss = self._train_step(X[idx], y[idx], loss_fn, optimizer)
                epoch_loss += loss * len(idx)
                seen += len(idx)
            self.history["train_loss"].append(epoch_loss / seen)

            if X_val is not None and y_val is not None:
                val_loss = loss_fn.forward(self.forward(X_val), y_val)
                self.history["val_loss"].append(val_loss)

            if verbose:
                msg = f"epoch {epoch + 1:>4}/{epochs}  train_loss={self.history['train_loss'][-1]:.5f}"
                if self.history["val_loss"]:
                    msg += f"  val_loss={self.history['val_loss'][-1]:.5f}"
                print(msg)
        return self.history

    # --- inference ----------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Raw model output (logits for CrossEntropyLoss, probabilities for Sigmoid/Softmax heads)."""
        return self.forward(X)

    def predict_classes(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Class labels: argmax for multi-column outputs, threshold for a single column."""
        out = self.forward(X)
        if out.shape[1] == 1:
            return (out[:, 0] >= threshold).astype(int)
        return np.argmax(out, axis=1)

    def evaluate(self, X: np.ndarray, y: np.ndarray, loss_fn, metric: Callable | None = None) -> dict[str, float]:
        """Return loss and, if given, a metric(y_true, y_pred_classes)."""
        result = {"loss": loss_fn.forward(self.forward(X), y)}
        if metric is not None:
            result["metric"] = float(metric(y, self.predict_classes(X)))
        return result

    # --- persistence --------------------------------------------------------
    def save(self, path: str) -> None:
        """Save all parameters to a .npz file. Architecture must be rebuilt by the caller on load."""
        arrays = {f"param_{i}": p for i, p in enumerate(self.parameters())}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, **arrays)

    def load(self, path: str) -> None:
        """Load parameters saved by save() into an architecture with identical shapes."""
        params = self.parameters()
        with np.load(path) as data:
            if len(data.files) != len(params):
                raise ValueError(f"File has {len(data.files)} arrays, model expects {len(params)}")
            for i, p in enumerate(params):
                arr = data[f"param_{i}"]
                if arr.shape != p.shape:
                    raise ValueError(f"Shape mismatch for param_{i}: file {arr.shape}, model {p.shape}")
                p[...] = arr
