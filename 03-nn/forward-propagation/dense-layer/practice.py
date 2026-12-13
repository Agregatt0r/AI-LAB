# Practice: Dense (Linear) layer from scratch with NumPy
# Z = X W + b,  W shape (d_in, d_out),  b shape (d_out,)

import numpy as np


class Dense:
    """Fully connected layer: forward pass only (backprop is in ../../backpropagation)."""

    def __init__(self, d_in, d_out, seed=0):
        if d_in <= 0 or d_out <= 0:
            raise ValueError("Layer sizes must be positive")
        rng = np.random.default_rng(seed)
        # He initialization (suits ReLU)
        self.W = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_out))
        self.b = np.zeros(d_out)

    def forward(self, X):
        if X.ndim != 2:
            raise ValueError(f"Expected 2D batch (N, d_in), got shape {X.shape}")
        if X.shape[1] != self.W.shape[0]:
            raise ValueError(f"Expected d_in={self.W.shape[0]}, got {X.shape[1]}")
        return X @ self.W + self.b


if __name__ == "__main__":
    # 1. Manual example from README
    layer = Dense(2, 2)
    layer.W = np.array([[0.5, 1.0],
                        [-1.0, 0.0]])  # columns are neuron weights
    layer.b = np.array([0.5, -0.5])
    x = np.array([[1.0, 2.0]])

    z = layer.forward(x)
    print("Z =", z)
    assert np.allclose(z, [[-1.0, 0.5]])

    # 2. Bias is broadcast to every row of the batch
    X = np.array([[1.0, 2.0],
                  [0.0, 0.0],
                  [3.0, -1.0]])
    Z = layer.forward(X)
    print("\nBatch output shape:", Z.shape)
    assert Z.shape == (3, 2)
    assert np.allclose(Z[1], layer.b)  # zero input -> output equals bias

    # 3. Shape validation
    for bad in [np.ones(2), np.ones((4, 3))]:
        try:
            layer.forward(bad)
        except ValueError as err:
            print(f"Caught expected error for shape {bad.shape}: {err}")

    # 4. He initialization statistics
    big = Dense(400, 300, seed=1)
    print(f"\nHe init std: measured {big.W.std():.4f}, expected {np.sqrt(2/400):.4f}")
    assert abs(big.W.std() - np.sqrt(2 / 400)) < 0.005
    print("Dense layer checks passed.")
