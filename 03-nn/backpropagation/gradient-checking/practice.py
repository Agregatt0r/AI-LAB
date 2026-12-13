# Practice: Gradient checking for a full one-hidden-layer network.
# Compares hand-written backprop with central finite differences for every parameter.

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def bce(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def forward(params, X):
    A1 = np.tanh(X @ params["W1"] + params["b1"])
    P = sigmoid(A1 @ params["W2"] + params["b2"])
    return A1, P


def analytic_grads(params, X, y):
    A1, P = forward(params, X)
    N = X.shape[0]
    dZ2 = (P - y) / N
    dZ1 = (dZ2 @ params["W2"].T) * (1 - A1 ** 2)
    return {
        "W1": X.T @ dZ1,
        "b1": dZ1.sum(axis=0),
        "W2": A1.T @ dZ2,
        "b2": dZ2.sum(axis=0),
    }


def numeric_grads(params, X, y, h=1e-6):
    grads = {}
    for name, value in params.items():
        g = np.zeros_like(value)
        it = np.nditer(value, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            plus = {k: v.copy() for k, v in params.items()}
            minus = {k: v.copy() for k, v in params.items()}
            plus[name][idx] += h
            minus[name][idx] -= h
            loss_plus = bce(y, forward(plus, X)[1])
            loss_minus = bce(y, forward(minus, X)[1])
            g[idx] = (loss_plus - loss_minus) / (2 * h)
        grads[name] = g
    return grads


def relative_error(a, b):
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-12)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.normal(size=(5, 3))
    y = rng.integers(0, 2, size=(5, 1)).astype(float)

    params = {
        "W1": rng.normal(0, 0.5, size=(3, 4)),
        "b1": rng.normal(0, 0.1, size=4),
        "W2": rng.normal(0, 0.5, size=(4, 1)),
        "b2": rng.normal(0, 0.1, size=1),
    }

    ana = analytic_grads(params, X, y)
    num = numeric_grads(params, X, y)

    all_ok = True
    for name in params:
        err = relative_error(ana[name], num[name])
        status = "OK" if err < 1e-6 else "FAIL"
        all_ok &= err < 1e-6
        print(f"{name}: shape {params[name].shape}, relative error = {err:.2e} [{status}]")

    assert all_ok
    print("\nAll gradients match finite differences: backpropagation is correct.")

    # Demonstrate that a bug is detected: drop the tanh derivative
    buggy = dict(ana)
    A1, P = forward(params, X)
    buggy_dZ1 = ((P - y) / X.shape[0] @ params["W2"].T)  # missing (1 - A1^2)
    buggy["W1"] = X.T @ buggy_dZ1
    err_bug = relative_error(buggy["W1"], num["W1"])
    print(f"\nBuggy W1 gradient (missing tanh'): relative error = {err_bug:.2e} -> detected")
    assert err_bug > 1e-3
