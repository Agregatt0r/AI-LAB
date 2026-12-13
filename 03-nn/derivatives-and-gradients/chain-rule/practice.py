# Practice: Chain rule on composed functions and on a sigmoid neuron

import numpy as np


def y_of_x(x):
    return (3 * x + 1) ** 2


def dy_dx_analytic(x):
    # chain rule: dy/du * du/dx = 2u * 3
    return 6 * (3 * x + 1)


def numerical_derivative(func, x, h=1e-6):
    return (func(x + h) - func(x - h)) / (2 * h)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


if __name__ == "__main__":
    # 1. Composition from README
    print(f"dy/dx at x=1: analytic={dy_dx_analytic(1.0):.4f} (expected 24)")
    assert np.isclose(dy_dx_analytic(1.0), 24.0)
    assert np.isclose(numerical_derivative(y_of_x, 1.0), 24.0, atol=1e-5)

    # 2. Chain of three functions: y = sin(x^2)  -> dy/dx = cos(x^2) * 2x
    f3 = lambda x: np.sin(x ** 2)
    x0 = 0.7
    analytic = np.cos(x0 ** 2) * 2 * x0
    numeric = numerical_derivative(f3, x0)
    print(f"y=sin(x^2) at x=0.7: analytic={analytic:.6f}, numeric={numeric:.6f}")
    assert np.isclose(analytic, numeric, atol=1e-5)

    # 3. Neuron: a = sigmoid(w x + b), L = 0.5 (a - y)^2
    # dL/dw = (a - y) * a(1-a) * x  (chain rule through the activation)
    x, y, w, b = 1.5, 1.0, 0.3, -0.2

    def loss(w_):
        a = sigmoid(w_ * x + b)
        return 0.5 * (a - y) ** 2

    a = sigmoid(w * x + b)
    analytic_dw = (a - y) * a * (1 - a) * x
    numeric_dw = numerical_derivative(loss, w)
    print(f"\ndL/dw analytic = {analytic_dw:.6f}, numeric = {numeric_dw:.6f}")
    assert np.isclose(analytic_dw, numeric_dw, atol=1e-6)
    print("Chain rule checks passed.")
