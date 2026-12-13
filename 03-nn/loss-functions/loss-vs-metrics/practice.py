# Practice: Loss (training signal) vs accuracy (evaluation metric)
# Two models with identical accuracy but very different loss.

import numpy as np


def binary_cross_entropy(y_true, y_prob, eps=1e-15):
    p = np.clip(y_prob, eps, 1.0 - eps)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def accuracy(y_true, y_prob, threshold=0.5):
    return np.mean((y_prob >= threshold).astype(int) == y_true)


if __name__ == "__main__":
    y = np.array([1, 1, 0, 0])
    model_a = np.array([0.51, 0.52, 0.49, 0.48])  # barely on the right side
    model_b = np.array([0.99, 0.98, 0.01, 0.02])  # confident and correct

    for name, p in [("Model A (uncertain)", model_a), ("Model B (confident)", model_b)]:
        print(f"{name}: accuracy = {accuracy(y, p):.2f}, BCE = {binary_cross_entropy(y, p):.4f}")

    assert accuracy(y, model_a) == accuracy(y, model_b) == 1.0
    assert binary_cross_entropy(y, model_b) < binary_cross_entropy(y, model_a)

    # Accuracy is piecewise constant: small weight changes often do not change it
    shifts = np.linspace(-0.02, 0.02, 9)
    accs = [accuracy(y, np.clip(model_a + s, 0, 1)) for s in shifts]
    losses = [binary_cross_entropy(y, np.clip(model_a + s, 1e-6, 1 - 1e-6)) for s in shifts]
    print("\nShift | accuracy | BCE")
    for s, a, l in zip(shifts, accs, losses):
        print(f"{s:+.3f} | {a:.2f}     | {l:.4f}")
    print("\nAccuracy jumps in steps (it only changes when a prediction crosses 0.5),")
    print("while BCE changes smoothly with every weight change: loss is the training signal.")
