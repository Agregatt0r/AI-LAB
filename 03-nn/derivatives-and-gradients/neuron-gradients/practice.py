# Practice: Gradients of a single sigmoid neuron with respect to w and b,
# verified against finite differences.

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def neuron_loss(w, b, x, y):
    a = sigmoid(w * x + b)
    return 0.5 * (a - y) ** 2


def neuron_gradients(w, b, x, y):
    """Analytical gradients: dL/dw = delta * x, dL/db = delta, with delta = (a - y) a (1 - a)."""
    z = w * x + b
    a = sigmoid(z)
    delta = (a - y) * a * (1 - a)
    return delta * x, delta


def numerical_gradients(w, b, x, y, h=1e-6):
    dw = (neuron_loss(w + h, b, x, y) - neuron_loss(w - h, b, x, y)) / (2 * h)
    db = (neuron_loss(w, b + h, x, y) - neuron_loss(w, b - h, x, y)) / (2 * h)
    return dw, db


if __name__ == "__main__":
    # 1. Manual example from README
    x, y, w, b = 2.0, 1.0, 0.5, 0.0
    dw, db = neuron_gradients(w, b, x, y)
    print(f"Analytic: dL/dw = {dw:.4f}, dL/db = {db:.4f}")
    assert np.isclose(dw, -0.1058, atol=1e-4)
    assert np.isclose(db, -0.0529, atol=1e-4)

    # 2. Finite-difference verification at random points
    rng = np.random.default_rng(0)
    for _ in range(5):
        w, b = rng.normal(size=2)
        x, y = rng.normal(), float(rng.integers(0, 2))
        a_dw, a_db = neuron_gradients(w, b, x, y)
        n_dw, n_db = numerical_gradients(w, b, x, y)
        assert np.isclose(a_dw, n_dw, atol=1e-7)
        assert np.isclose(a_db, n_db, atol=1e-7)
    print("Analytical and numerical gradients agree at 5 random points.")

    # 3. Saturation: a very confident wrong prediction gives a tiny gradient
    dw_sat, _ = neuron_gradients(w=10.0, b=0.0, x=1.0, y=0.0)
    dw_ok, _ = neuron_gradients(w=0.0, b=0.0, x=1.0, y=0.0)
    print(f"\nSaturated neuron (z=10, wrong label): |dL/dw| = {abs(dw_sat):.6f}")
    print(f"Unsaturated neuron (z=0, wrong label): |dL/dw| = {abs(dw_ok):.6f}")
    assert abs(dw_sat) < abs(dw_ok)
    print("Gradient checks passed.")
