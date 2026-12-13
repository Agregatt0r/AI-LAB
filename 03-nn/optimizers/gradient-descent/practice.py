# Practice: Batch GD, SGD, and mini-batch GD on the same linear regression problem.
# Also: effect of the learning rate and epochs/iterations/batches bookkeeping.

import numpy as np


def mse_and_grad(w, b, X, y):
    n = X.shape[0]
    err = X @ w + b - y
    loss = np.mean(err ** 2)
    dw = 2.0 / n * X.T @ err
    db = 2.0 / n * err.sum()
    return loss, dw, db


def train(X, y, lr, epochs, batch_size, seed=0):
    """batch_size = N -> batch GD, batch_size = 1 -> SGD, otherwise mini-batch."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    history = []
    iterations = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            _, dw, db = mse_and_grad(w, b, X[idx], y[idx])
            w -= lr * dw
            b -= lr * db
            iterations += 1
        history.append(mse_and_grad(w, b, X, y)[0])
    return w, b, history, iterations


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, d = 200, 3
    X = rng.normal(size=(N, d))
    true_w, true_b = np.array([2.0, -1.0, 0.5]), 1.0
    y = X @ true_w + true_b + rng.normal(0, 0.1, size=N)

    # 1. Epochs / iterations / batches bookkeeping
    _, _, _, it = train(X, y, lr=0.1, epochs=5, batch_size=50)
    print(f"N=200, batch=50 -> iterations per epoch = {int(np.ceil(200 / 50))}, after 5 epochs: {it}")
    assert it == 20

    # 2. Compare the three variants with the same budget of epochs
    # Batch GD makes only one update per epoch, so it needs a larger step size.
    variants = {"batch GD": N, "mini-batch (32)": 32, "SGD": 1}
    results = {}
    for name, bs in variants.items():
        lr_v = {N: 0.1, 32: 0.05, 1: 0.01}[bs]
        w, b, hist, its = train(X, y, lr=lr_v, epochs=100, batch_size=bs)
        results[name] = (hist[-1], its)
        print(f"{name:<18} final MSE = {hist[-1]:.5f}, iterations = {its}")

    for name, (loss, _) in results.items():
        assert loss < 0.05, f"{name} did not converge"

    # 3. Learning rate effect (batch GD)
    print("\nLearning rate sweep (batch GD, 50 epochs):")
    for lr in [0.001, 0.01, 0.1, 0.5]:
        _, _, hist, _ = train(X, y, lr=lr, epochs=50, batch_size=N)
        status = "diverged" if not np.isfinite(hist[-1]) or hist[-1] > 1e3 else f"MSE = {hist[-1]:.5f}"
        print(f"  lr={lr:<6} {status}")
    print("Gradient descent variants checks passed.")
