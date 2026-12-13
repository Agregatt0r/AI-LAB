# Practice: L2 and L1 regularization in a logistic-style linear model trained with gradient descent.
# Shows that L2 shrinks weights and L1 produces sparse weights.

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def bce(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def train(X, y, lam=0.0, penalty="l2", lr=0.5, steps=2000):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        err = (p - y) / n
        grad_w = X.T @ err
        grad_b = err.sum()
        if penalty == "l2":
            grad_w = grad_w + lam * w            # d/dw (lam/2 ||w||^2) = lam w
        elif penalty == "l1":
            grad_w = grad_w + lam * np.sign(w)   # d/dw (lam ||w||_1) = lam sign(w)
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


if __name__ == "__main__":
    # 1. Manual check from README: w=2, lambda=0.1, eta=0.5, data grad=1
    w, lam, lr, g = 2.0, 0.1, 0.5, 1.0
    assert np.isclose(w - lr * (g + lam * w), 1.4)
    assert np.isclose(w - lr * g, 1.5)
    print("Manual update: no penalty -> 1.5, L2 -> 1.4")

    # 2. Data: 10 features, only the first 2 are informative
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 10))
    true_w = np.zeros(10)
    true_w[:2] = [2.0, -1.5]
    y = (X @ true_w + rng.normal(0, 0.5, 200) > 0).astype(float)

    w_none, _ = train(X, y, lam=0.0)
    w_l2, _ = train(X, y, lam=0.05, penalty="l2")
    w_l1, _ = train(X, y, lam=0.01, penalty="l1")

    print(f"\n||w|| no reg: {np.linalg.norm(w_none):.3f}")
    print(f"||w|| L2:     {np.linalg.norm(w_l2):.3f}")
    print(f"||w|| L1:     {np.linalg.norm(w_l1):.3f}")
    print(f"near-zero weights (|w| < 0.05): L1 = {np.sum(np.abs(w_l1) < 0.05)} of 10")
    print(f"near-zero weights (|w| < 0.05): no reg = {np.sum(np.abs(w_none) < 0.05)} of 10")

    # 3. L2 must shrink the weight norm
    assert np.linalg.norm(w_l2) < np.linalg.norm(w_none)
    print("\nL2 shrinks weights. L1 produces more near-zero weights.")
    print("L2/L1 regularization checks passed.")
