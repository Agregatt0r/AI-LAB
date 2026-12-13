# Practice: Derivatives by hand, and verification with central finite differences

import numpy as np


def f(x):
    return x ** 3


def f_prime(x):
    return 3 * x ** 2


def g(x):
    return 3 * x ** 2 + 2 * x


def g_prime(x):
    return 6 * x + 2


def numerical_derivative(func, x, h=1e-6):
    """Central difference approximation of f'(x)."""
    return (func(x + h) - func(x - h)) / (2 * h)


if __name__ == "__main__":
    # 1. Manual values
    print(f"f'(2) for f(x)=x^3 = {f_prime(2.0)} (expected 12)")
    assert f_prime(2.0) == 12.0

    print(f"g'(1) for g(x)=3x^2+2x = {g_prime(1.0)} (expected 8)")
    assert g_prime(1.0) == 8.0

    # 2. Finite differences match the analytical derivative
    for x in [-2.0, 0.5, 2.0]:
        analytic = f_prime(x)
        numeric = numerical_derivative(f, x)
        print(f"x={x:+.1f}: analytic={analytic:.6f}, numeric={numeric:.6f}")
        assert np.isclose(analytic, numeric, atol=1e-5)

    # 3. Sign meaning: decreasing the function means moving against the slope
    x = 2.0
    step = 0.01
    print(f"\nf({x}) = {f(x):.4f}, f({x + step}) = {f(x + step):.4f} (slope > 0 -> f increases)")
    assert f(x + step) > f(x)
    print("Derivative checks passed.")
