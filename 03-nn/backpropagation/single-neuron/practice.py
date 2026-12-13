# Practice: Backpropagation for a single sigmoid neuron with binary cross-entropy.
# Forward: z = wx + b, a = sigmoid(z). Loss: BCE.
# Backward (by hand): dL/dz = a - y, dL/dw = mean((a - y) x), dL/db = mean(a - y).

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def bce(y, a, eps=1e-15):
    a = np.clip(a, eps, 1 - eps)
    return -np.mean(y * np.log(a) + (1 - y) * np.log(1 - a))


def forward(x, w, b):
    z = w * x + b
    a = sigmoid(z)
    return z, a


def backward(x, y, a):
    """Gradients of mean BCE w.r.t. w and b."""
    n = len(x)
    dz = (a - y) / n          # dL/dz, already averaged over the batch
    dw = np.sum(dz * x)       # dL/dw
    db = np.sum(dz)           # dL/db
    return dw, db


if __name__ == "__main__":
    # 1. Manual example from README (single example)
    x, y, w, b = np.array([2.0]), np.array([1.0]), 0.5, 0.0
    z, a = forward(x, w, b)
    dw, db = backward(x, y, a)
    print(f"z = {z[0]:.4f}, a = {a[0]:.4f}")
    print(f"dL/dw = {dw:.4f} (expected -0.5378), dL/db = {db:.4f} (expected -0.2689)")
    assert np.isclose(dw, -0.5378, atol=1e-4)
    assert np.isclose(db, -0.2689, atol=1e-4)

    # 2. Finite-difference check on a batch
    rng = np.random.default_rng(0)
    xb = rng.normal(size=20)
    yb = (xb > 0).astype(float)
    w, b = 0.3, -0.1

    _, ab = forward(xb, w, b)
    dw_a, db_a = backward(xb, yb, ab)

    h = 1e-6
    def loss_at(w_, b_):
        return bce(yb, forward(xb, w_, b_)[1])
    dw_n = (loss_at(w + h, b) - loss_at(w - h, b)) / (2 * h)
    db_n = (loss_at(w, b + h) - loss_at(w, b - h)) / (2 * h)
    print(f"\nbatch dL/dw: analytic {dw_a:.8f} | numeric {dw_n:.8f}")
    print(f"batch dL/db: analytic {db_a:.8f} | numeric {db_n:.8f}")
    assert np.isclose(dw_a, dw_n, atol=1e-7) and np.isclose(db_a, db_n, atol=1e-7)

    # 3. Train the neuron on a linearly separable problem (x > 0 -> class 1)
    w, b, lr = 0.0, 0.0, 0.5
    loss_start = bce(yb, forward(xb, w, b)[1])
    for epoch in range(300):
        _, a = forward(xb, w, b)
        dw, db = backward(xb, yb, a)
        w -= lr * dw
        b -= lr * db
    loss_end = bce(yb, forward(xb, w, b)[1])
    acc = np.mean((forward(xb, w, b)[1] >= 0.5) == yb)
    print(f"\nTraining: loss {loss_start:.4f} -> {loss_end:.4f}, accuracy = {acc:.2f}")
    assert loss_end < loss_start and acc == 1.0
    print("Single-neuron backpropagation checks passed.")
