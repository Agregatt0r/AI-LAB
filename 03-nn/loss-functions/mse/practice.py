# Practice: Mean Squared Error with NumPy, manual example, and gradient

import numpy as np


def mse_loss(y_pred, y_true):
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    if y_pred.shape != y_true.shape:
        raise ValueError(f"Shape mismatch: {y_pred.shape} vs {y_true.shape}")
    return np.mean((y_pred - y_true) ** 2)


def mse_gradient(y_pred, y_true):
    """Gradient of MSE with respect to each prediction."""
    n = y_pred.shape[0]
    return 2.0 * (y_pred - y_true) / n


if __name__ == "__main__":
    # 1. Manual example from README
    y = np.array([3.0, -1.0, 2.0])
    y_hat = np.array([2.5, 0.0, 2.0])
    loss = mse_loss(y_hat, y)
    print(f"MSE = {loss:.4f} (expected 0.4167)")
    assert np.isclose(loss, 0.4167, atol=1e-4)

    # 2. Perfect prediction gives zero loss
    assert mse_loss(y, y) == 0.0
    print("Perfect prediction -> MSE = 0")

    # 3. Outlier sensitivity: same data with one large error
    y_outlier = np.array([3.0, -1.0, 10.0])
    y_hat_outlier = np.array([2.5, 0.0, 2.0])
    print(f"MSE with one outlier error: {mse_loss(y_hat_outlier, y_outlier):.4f}")

    # 4. Gradient check against finite differences
    eps = 1e-6
    grad = mse_gradient(y_hat, y)
    numeric = np.zeros_like(y_hat)
    for i in range(len(y_hat)):
        plus, minus = y_hat.copy(), y_hat.copy()
        plus[i] += eps
        minus[i] -= eps
        numeric[i] = (mse_loss(plus, y) - mse_loss(minus, y)) / (2 * eps)
    print(f"Analytical gradient: {grad}")
    print(f"Numerical gradient:  {numeric}")
    assert np.allclose(grad, numeric, atol=1e-6)

    # 5. Shape validation
    try:
        mse_loss([1.0, 2.0], [1.0])
    except ValueError as err:
        print(f"Caught expected error: {err}")
    print("All MSE checks passed.")
