# Practice: Sigmoid and Tanh implemented with NumPy, with derivatives
# Compare both functions on the same inputs.

import numpy as np


def sigmoid(z):
    # Clip to avoid overflow in exp for very negative z
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh(z):
    return np.tanh(z)


def tanh_derivative(z):
    return 1.0 - np.tanh(z) ** 2


if __name__ == "__main__":
    z = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])

    print(f"{'z':>6} {'sigmoid':>10} {'tanh':>10} {'sigmoid\'':>10} {'tanh\'':>10}")
    for zi in z:
        print(
            f"{zi:6.1f} {sigmoid(zi):10.4f} {tanh(zi):10.4f} "
            f"{sigmoid_derivative(zi):10.4f} {tanh_derivative(zi):10.4f}"
        )

    # Checks against the values in README
    assert np.isclose(sigmoid(1.0), 0.7311, atol=1e-4)
    assert np.isclose(sigmoid_derivative(1.0), 0.1966, atol=1e-4)
    assert np.isclose(tanh(1.0), 0.7616, atol=1e-4)
    assert np.isclose(tanh_derivative(1.0), 0.4200, atol=1e-4)
    assert np.isclose(sigmoid_derivative(0.0), 0.25)
    assert np.isclose(tanh_derivative(0.0), 1.0)

    # Identity: tanh(z) = 2*sigmoid(2z) - 1
    zz = np.linspace(-5, 5, 101)
    assert np.allclose(tanh(zz), 2 * sigmoid(2 * zz) - 1)

    # Zero-centering: mean output over symmetric inputs
    print(f"\nMean sigmoid over [-5, 5]: {sigmoid(zz).mean():.4f} (not zero-centered)")
    print(f"Mean tanh over [-5, 5]:    {tanh(zz).mean():.4f} (zero-centered)")
    print("\nAll Sigmoid and Tanh checks passed.")
