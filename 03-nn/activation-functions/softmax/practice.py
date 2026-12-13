# Practice: Softmax with numerical stability, multiclass prediction, shift invariance

import numpy as np


def softmax(z):
    """Softmax over the last axis, stable for large logits. z shape: [N, K] or [K]."""
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.sum(e, axis=-1, keepdims=True)


if __name__ == "__main__":
    # 1. Manual example from README
    z = np.array([2.0, 1.0, 0.1])
    p = softmax(z)
    print(f"softmax({z}) = {np.round(p, 3)}")
    assert np.allclose(p, [0.659, 0.242, 0.099], atol=1e-3)
    assert np.isclose(p.sum(), 1.0)

    # 2. Shift invariance
    assert np.allclose(softmax(z), softmax(z + 100.0))
    print("Shift invariance holds: softmax(z) == softmax(z + 100)")

    # 3. Stability with huge logits (naive exp would overflow)
    big = np.array([1000.0, 1001.0, 1002.0])
    print(f"Stable softmax of large logits: {softmax(big)}")
    assert np.isclose(softmax(big).sum(), 1.0)

    # 4. Batch of examples: each row is a distribution over 3 classes
    logits = np.array([[2.0, 1.0, 0.1],
                       [0.5, 2.5, 0.3],
                       [0.0, 0.0, 0.0]])
    probs = softmax(logits)
    print("\nBatch probabilities:\n", np.round(probs, 3))
    assert np.allclose(probs.sum(axis=1), 1.0)

    preds = np.argmax(probs, axis=1)  # predicted classes
    print("Predicted classes:", preds)
    assert np.array_equal(preds, [0, 1, 0])  # ties resolve to the first index

    # 5. Binary case: softmax over two logits equals sigmoid of the difference
    z1, z2 = 0.7, -0.3
    s1 = softmax(np.array([z1, z2]))[0]
    sig = 1.0 / (1.0 + np.exp(-(z1 - z2)))
    assert np.isclose(s1, sig)
    print(f"\nBinary softmax = sigmoid(z1 - z2): {s1:.4f} == {sig:.4f}")
    print("All softmax checks passed.")
