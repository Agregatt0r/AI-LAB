# Practice: Backward pass for a Dense layer, verified by finite differences.
# Forward:  Z = X W + b
# Backward: dW = X^T G,  db = sum(G, axis=0),  dX = G W^T
# where G = dL/dZ is supplied by the next layer.

import numpy as np


class Dense:
    def __init__(self, d_in, d_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_out))
        self.b = np.zeros(d_out)
        self.X = None  # cached input for backward

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, G):
        """G: dL/dZ, shape (N, d_out). Returns dL/dX, and stores dW, db."""
        if G.shape != (self.X.shape[0], self.W.shape[1]):
            raise ValueError(f"Upstream gradient must be {(self.X.shape[0], self.W.shape[1])}, got {G.shape}")
        self.dW = self.X.T @ G
        self.db = G.sum(axis=0)
        return G @ self.W.T


if __name__ == "__main__":
    # 1. Manual example from README
    layer = Dense(2, 2)
    layer.W = np.array([[0.5, 1.0],
                        [-1.0, 0.0]])
    layer.b = np.array([0.5, -0.5])
    X = np.array([[1.0, 2.0]])
    layer.forward(X)
    dX = layer.backward(np.array([[1.0, 2.0]]))
    print("dW =\n", layer.dW)
    print("db =", layer.db, "| dX =", dX)
    assert np.allclose(layer.dW, [[1.0, 2.0], [2.0, 4.0]])
    assert np.allclose(layer.db, [1.0, 2.0])
    assert np.allclose(dX, [[2.5, -1.0]])

    # 2. Finite-difference check with a random upstream gradient
    rng = np.random.default_rng(0)
    N, d_in, d_out = 6, 4, 3
    layer = Dense(d_in, d_out, seed=1)
    X = rng.normal(size=(N, d_in))
    G = rng.normal(size=(N, d_out))  # random upstream gradient

    # Scalar loss L = sum(Z * G)  =>  dL/dZ = G
    def loss(Xv, W, b):
        return np.sum((Xv @ W + b) * G)

    layer.forward(X)
    dX = layer.backward(G)

    h = 1e-6
    num_dW = np.zeros_like(layer.W)
    for i in range(d_in):
        for j in range(d_out):
            Wp, Wm = layer.W.copy(), layer.W.copy()
            Wp[i, j] += h
            Wm[i, j] -= h
            num_dW[i, j] = (loss(X, Wp, layer.b) - loss(X, Wm, layer.b)) / (2 * h)

    num_dX = np.zeros_like(X)
    for i in range(N):
        for k in range(d_in):
            Xp, Xm = X.copy(), X.copy()
            Xp[i, k] += h
            Xm[i, k] -= h
            num_dX[i, k] = (loss(Xp, layer.W, layer.b) - loss(Xm, layer.W, layer.b)) / (2 * h)

    print("\ndW max abs error:", np.max(np.abs(layer.dW - num_dW)))
    print("dX max abs error:", np.max(np.abs(dX - num_dX)))
    assert np.allclose(layer.dW, num_dW, atol=1e-6)
    assert np.allclose(dX, num_dX, atol=1e-6)

    # 3. Shape validation
    try:
        layer.backward(np.ones((N, d_out + 1)))
    except ValueError as err:
        print(f"Caught expected error: {err}")
    print("Dense backward checks passed.")
