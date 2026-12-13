# Practice: Biological analogy vs mathematical neuron (AND gate with fixed weights)
# A single neuron with a step activation can implement the logical AND function.

import numpy as np


# Analogy mapping (biological → artificial)
ANALOGY = {
    "dendrites (inputs)": "x_i",
    "synaptic strength": "w_i",
    "soma (integration)": "z = w·x + b",
    "firing threshold": "a = step(z)",
    "axon (output)": "a",
}


def step(z):
    """Step activation: fires (1) if the signal is non-negative, else 0."""
    return (z >= 0).astype(int)


def artificial_neuron(X, w, b):
    """Compute the output of one neuron for a batch of inputs X (shape: [N, n])."""
    z = X @ w + b
    return step(z)


if __name__ == "__main__":
    print("--- Biological analogy ---")
    for bio, art in ANALOGY.items():
        print(f"{bio:<22} -> {art}")

    # Truth table of AND: output is 1 only when both inputs are 1
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_and = np.array([0, 0, 0, 1])

    # Manually chosen weights: w = [1, 1], b = -1.5
    # z = x1 + x2 - 1.5  →  z >= 0 only for [1, 1]
    w = np.array([1.0, 1.0])
    b = -1.5

    preds = artificial_neuron(X, w, b)
    z = X @ w + b

    print("\n--- AND gate with w = [1, 1], b = -1.5 ---")
    for x, zi, p, t in zip(X, z, preds, y_and):
        print(f"x = {x} | z = {zi:+.1f} | prediction = {p} | target = {t}")

    assert np.array_equal(preds, y_and)
    print("\nNeuron implements AND correctly.")

    # Same neuron with OR weights: z = x1 + x2 - 0.5
    y_or = np.array([0, 1, 1, 1])
    preds_or = artificial_neuron(X, np.array([1.0, 1.0]), -0.5)
    assert np.array_equal(preds_or, y_or)
    print("Changing only the bias turns the same neuron into an OR gate.")
