# Practice: Logits vs probabilities vs predicted classes

import numpy as np


def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


if __name__ == "__main__":
    # Multiclass: logits -> probabilities -> predicted class
    logits = np.array([[2.0, 1.0, 0.1],
                       [-1.0, 3.0, 0.5],
                       [0.2, 0.1, 0.0]])

    probs = softmax(logits)
    classes = np.argmax(probs, axis=1)
    classes_from_logits = np.argmax(logits, axis=1)

    print("Logits:\n", logits)
    print("Probabilities:\n", np.round(probs, 3))
    print("Predicted classes:", classes)

    # Argmax over logits and over probabilities give the same class
    assert np.array_equal(classes, classes_from_logits)
    assert np.allclose(probs.sum(axis=1), 1.0)
    print("argmax(logits) == argmax(probabilities): True")

    # Binary: threshold on logit 0 is the same as threshold 0.5 on probability
    z = np.array([-2.0, -0.1, 0.0, 0.1, 2.0])
    p = sigmoid(z)
    by_logit = (z >= 0).astype(int)
    by_prob = (p >= 0.5).astype(int)
    print("\nBinary logits:       ", z)
    print("Probabilities:       ", np.round(p, 3))
    print("Class via logit >= 0:", by_logit)
    print("Class via prob >= 0.5:", by_prob)
    assert np.array_equal(by_logit, by_prob)

    # Common bug: applying softmax twice
    double = softmax(probs)
    print(f"\nSoftmax applied twice changes the output: {np.round(double[0], 3)} vs {np.round(probs[0], 3)}")
    assert not np.allclose(double, probs)
    print("All logits/probabilities/classes checks passed.")
