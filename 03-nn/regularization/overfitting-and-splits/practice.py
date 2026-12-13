# Practice: Deliberately create overfitting with a polynomial model, then compare
# train loss and validation loss as model capacity grows.

import numpy as np


def make_data(n, rng):
    x = rng.uniform(-1, 1, size=n)
    y = np.sin(3 * x) + rng.normal(0, 0.2, size=n)  # noisy nonlinear target
    return x, y


def poly_features(x, degree):
    return np.vander(x, N=degree + 1, increasing=True)  # [1, x, x^2, ...]


def fit_least_squares(X, y):
    # Solve min ||Xw - y||^2 (closed form, no regularization)
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return w


def mse(X, y, w):
    return np.mean((X @ w - y) ** 2)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x_tr, y_tr = make_data(15, rng)    # small training set -> easy to overfit
    x_va, y_va = make_data(200, rng)   # large validation set

    print(f"{'degree':>6} {'params':>7} {'train MSE':>10} {'val MSE':>10} {'gap':>8}")
    rows = []
    for degree in [1, 3, 5, 9, 12]:
        Xtr = poly_features(x_tr, degree)
        Xva = poly_features(x_va, degree)
        w = fit_least_squares(Xtr, y_tr)
        tr, va = mse(Xtr, y_tr, w), mse(Xva, y_va, w)
        rows.append((degree, tr, va))
        print(f"{degree:>6} {degree + 1:>7} {tr:>10.4f} {va:>10.4f} {va - tr:>8.4f}")

    # Underfitting: degree 1 has high train error
    # Overfitting: high degree drives train loss down while validation loss goes up
    _, tr_low, va_low = rows[1]
    _, tr_high, va_high = rows[-1]
    assert tr_high < tr_low            # more capacity fits training data better
    assert va_high > va_low            # but generalizes worse
    print("\nHigh-degree model: train MSE is lower, validation MSE is higher -> overfitting.")
