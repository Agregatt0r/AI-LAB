# Practice: Why linear layers collapse, why XOR needs nonlinearity
# 1. Two linear layers without activation equal one linear layer.
# 2. No linear classifier can solve XOR (brute-force search over a grid).
# 3. A hidden layer with ReLU can represent XOR by hand.

import numpy as np


def linear_two_layers(x, W1, b1, W2, b2):
    return W2 @ (W1 @ x + b1) + b2


def linear_one_layer(x, W, b):
    return W @ x + b


def step(z):
    return (z >= 0).astype(int)


def relu(z):
    return np.maximum(0.0, z)


if __name__ == "__main__":
    rng = np.random.default_rng(1)

    # ---- 1. Collapse of stacked linear layers ----
    W1, b1 = rng.normal(size=(4, 3)), rng.normal(size=4)
    W2, b2 = rng.normal(size=(2, 4)), rng.normal(size=2)
    x = rng.normal(size=3)

    W_combined = W2 @ W1
    b_combined = W2 @ b1 + b2

    out_two = linear_two_layers(x, W1, b1, W2, b2)
    out_one = linear_one_layer(x, W_combined, b_combined)
    print("1. Two linear layers vs one combined layer:")
    print(f"   two layers: {out_two}")
    print(f"   one layer:  {out_one}")
    assert np.allclose(out_two, out_one)
    print("   -> identical: depth without nonlinearity adds nothing.\n")

    # ---- 2. Brute-force search: best linear classifier for XOR ----
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y_xor = np.array([0, 1, 1, 0])

    grid = np.linspace(-2, 2, 41)
    best_acc, best_params = 0.0, None
    for w1 in grid:
        for w2 in grid:
            for b in grid:
                preds = step(X @ np.array([w1, w2]) + b)
                acc = np.mean(preds == y_xor)
                if acc > best_acc:
                    best_acc, best_params = acc, (w1, w2, b)

    print("2. Best linear classifier for XOR (grid search):")
    print(f"   best accuracy = {best_acc:.2f} with (w1, w2, b) = {best_params}")
    assert best_acc == 0.75  # never 1.0
    print("   -> a line cannot classify all 4 XOR points.\n")

    # ---- 3. Hand-built ReLU network that solves XOR ----
    # h1 = ReLU(x1 + x2),  h2 = ReLU(x1 + x2 - 1)
    # y  = h1 - 2 * h2
    W_h = np.array([[1.0, 1.0], [1.0, 1.0]])
    b_h = np.array([0.0, -1.0])
    w_out = np.array([1.0, -2.0])

    H = relu(X @ W_h.T + b_h)
    y_hat = H @ w_out
    print("3. Hand-built ReLU network for XOR:")
    for xi, yi, yh in zip(X, y_xor, y_hat):
        print(f"   x = {xi} -> output = {yh:.0f} (target {yi})")
    assert np.allclose(y_hat, y_xor)
    print("   -> the hidden layer makes XOR solvable.")
