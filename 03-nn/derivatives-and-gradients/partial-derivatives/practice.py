# Practice: Partial derivatives and the gradient vector, checked by finite differences

import numpy as np


def f(v):
    x, y = v
    return x ** 2 * y + 3 * y


def grad_f_analytic(v):
    x, y = v
    return np.array([2 * x * y, x ** 2 + 3])


def numerical_gradient(func, v, h=1e-6):
    """Central differences for each coordinate separately."""
    v = np.asarray(v, dtype=float)
    grad = np.zeros_like(v)
    for i in range(v.size):
        step = np.zeros_like(v)
        step[i] = h
        grad[i] = (func(v + step) - func(v - step)) / (2 * h)
    return grad


if __name__ == "__main__":
    point = np.array([2.0, 1.0])
    analytic = grad_f_analytic(point)
    numeric = numerical_gradient(f, point)
    print(f"Analytic gradient at (2, 1): {analytic} (expected [4, 7])")
    print(f"Numeric  gradient at (2, 1): {numeric}")
    assert np.allclose(analytic, [4.0, 7.0])
    assert np.allclose(analytic, numeric, atol=1e-5)

    # Gradient points uphill: stepping along -grad decreases f
    lr = 0.01
    new_point = point - lr * analytic
    print(f"\nf before: {f(point):.4f}, after gradient step: {f(new_point):.4f}")
    assert f(new_point) < f(point)

    # Check at several random points
    rng = np.random.default_rng(0)
    for _ in range(5):
        p = rng.normal(size=2)
        assert np.allclose(grad_f_analytic(p), numerical_gradient(f, p), atol=1e-5)
    print("Partial derivatives verified at 5 random points.")
