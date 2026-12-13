# Practice: Binary Cross-Entropy with NumPy, manual example, and behavior on right/wrong predictions

import numpy as np


def binary_cross_entropy(y_true, y_prob, eps=1e-15):
    y_true = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)
    return -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))


def bce_gradient_wrt_logit(y_true, y_prob):
    """With sigmoid output, dBCE/dz = (p - y) / N."""
    return (y_prob - y_true) / len(y_true)


if __name__ == "__main__":
    # 1. Manual values from README
    print(f"y=1, p=0.9 -> BCE = {binary_cross_entropy([1], [0.9]):.4f} (expected 0.1054)")
    print(f"y=1, p=0.1 -> BCE = {binary_cross_entropy([1], [0.1]):.4f} (expected 2.3026)")
    assert np.isclose(binary_cross_entropy([1], [0.9]), 0.1054, atol=1e-4)
    assert np.isclose(binary_cross_entropy([1], [0.1]), 2.3026, atol=1e-4)

    # 2. Behavior on right vs wrong predictions over a batch
    y = np.array([1, 0, 1, 0])
    good = np.array([0.95, 0.05, 0.9, 0.1])
    bad = np.array([0.05, 0.95, 0.1, 0.9])
    print(f"\nCorrect predictions loss: {binary_cross_entropy(y, good):.4f}")
    print(f"Wrong predictions loss:   {binary_cross_entropy(y, bad):.4f}")
    assert binary_cross_entropy(y, good) < binary_cross_entropy(y, bad)

    # 3. Stability: p = 0 or 1 exactly must not produce inf/nan
    loss_edge = binary_cross_entropy([1, 0], [0.0, 1.0])
    print(f"Edge case p in {{0, 1}}: loss = {loss_edge:.4f} (finite)")
    assert np.isfinite(loss_edge)

    # 4. Gradient w.r.t. logit: p - y, checked by finite differences on z
    z = np.array([0.5, -1.2, 2.0, -0.3])
    y = np.array([1.0, 0.0, 1.0, 1.0])
    p = 1.0 / (1.0 + np.exp(-z))
    analytic = bce_gradient_wrt_logit(y, p)

    eps = 1e-6
    numeric = np.zeros_like(z)
    for i in range(len(z)):
        zp, zm = z.copy(), z.copy()
        zp[i] += eps
        zm[i] -= eps
        pp = 1.0 / (1.0 + np.exp(-zp))
        pm = 1.0 / (1.0 + np.exp(-zm))
        numeric[i] = (binary_cross_entropy(y, pp) - binary_cross_entropy(y, pm)) / (2 * eps)
    print(f"\nAnalytical dBCE/dz: {analytic}")
    print(f"Numerical  dBCE/dz: {numeric}")
    assert np.allclose(analytic, numeric, atol=1e-6)
    print("All BCE checks passed.")
