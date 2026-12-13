# Practice: Categorical Cross-Entropy with one-hot targets and softmax probabilities

import numpy as np


def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def one_hot(labels, num_classes):
    out = np.zeros((len(labels), num_classes))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def categorical_cross_entropy(y_onehot, probs, eps=1e-15):
    p = np.clip(probs, eps, 1.0 - eps)
    return -np.mean(np.sum(y_onehot * np.log(p), axis=1))


if __name__ == "__main__":
    # 1. Manual example from README
    y = one_hot(np.array([1]), 3)
    probs = np.array([[0.2, 0.7, 0.1]])
    print(f"Correct class probability 0.7 -> CCE = {categorical_cross_entropy(y, probs):.4f} (expected 0.3567)")
    assert np.isclose(categorical_cross_entropy(y, probs), 0.3567, atol=1e-4)

    wrong = np.array([[0.7, 0.2, 0.1]])
    print(f"Wrong prediction -> CCE = {categorical_cross_entropy(y, wrong):.4f} (expected 1.6094)")
    assert np.isclose(categorical_cross_entropy(y, wrong), 1.6094, atol=1e-4)

    # 2. Batch with logits -> softmax -> loss
    labels = np.array([0, 2, 1])
    logits = np.array([[2.0, 0.5, -1.0],
                       [0.1, 0.2, 3.0],
                       [0.0, 1.5, 0.3]])
    Y = one_hot(labels, 3)
    P = softmax(logits)
    loss = categorical_cross_entropy(Y, P)
    print(f"\nBatch CCE = {loss:.4f}")
    print("Predicted classes:", np.argmax(P, axis=1), "| true labels:", labels)

    # 3. Gradient with respect to logits is (p - y) / N
    analytic = (P - Y) / len(labels)
    eps = 1e-6
    numeric = np.zeros_like(logits)
    for i in range(logits.shape[0]):
        for k in range(logits.shape[1]):
            zp, zm = logits.copy(), logits.copy()
            zp[i, k] += eps
            zm[i, k] -= eps
            numeric[i, k] = (
                categorical_cross_entropy(Y, softmax(zp)) - categorical_cross_entropy(Y, softmax(zm))
            ) / (2 * eps)
    assert np.allclose(analytic, numeric, atol=1e-6)
    print("Gradient w.r.t. logits equals (p - y)/N (verified by finite differences).")

    # 4. Confident and correct vs confident and wrong
    print(f"\nConfident correct loss: {categorical_cross_entropy(one_hot([0], 3), np.array([[0.98, 0.01, 0.01]])):.4f}")
    print(f"Confident wrong loss:   {categorical_cross_entropy(one_hot([0], 3), np.array([[0.01, 0.98, 0.01]])):.4f}")
    print("All categorical cross-entropy checks passed.")
