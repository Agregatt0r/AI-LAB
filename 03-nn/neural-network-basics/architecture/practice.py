# Practice: Layers, shapes, and a forward pass through a 3 → 4 → 1 network
# Parameters are initialized randomly, so only shapes and counts are checked.

import numpy as np


def dense_forward(A_prev, W, b):
    """Linear part of a dense layer: Z = A_prev W^T + b (one row per example)."""
    return A_prev @ W.T + b


def count_parameters(layer_sizes):
    """Count weights and biases for a fully connected network."""
    total = 0
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        total += n_in * n_out + n_out
    return total


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    layer_sizes = [3, 4, 1]  # input, hidden, output
    print(f"Architecture: {layer_sizes}")
    print(f"Total parameters: {count_parameters(layer_sizes)} (expected 21)")
    assert count_parameters(layer_sizes) == 21

    # Parameters of each layer
    W1 = rng.normal(0, 0.5, size=(4, 3))  # hidden layer: 4 neurons, 3 inputs each
    b1 = np.zeros(4)
    W2 = rng.normal(0, 0.5, size=(1, 4))  # output layer: 1 neuron, 4 inputs
    b2 = np.zeros(1)

    print(f"\nW1 shape: {W1.shape}, b1 shape: {b1.shape}")
    print(f"W2 shape: {W2.shape}, b2 shape: {b2.shape}")

    # Forward pass for a batch of 5 examples (shape: [5, 3])
    X = rng.normal(size=(5, 3))
    H = np.tanh(dense_forward(X, W1, b1))   # hidden activations: [5, 4]
    Y_hat = dense_forward(H, W2, b2)        # output: [5, 1]

    print(f"\nInput X:       {X.shape}")
    print(f"Hidden H:      {H.shape}")
    print(f"Output Y_hat:  {Y_hat.shape}")

    assert H.shape == (5, 4)
    assert Y_hat.shape == (5, 1)
    print("\nAll layer shapes are consistent.")
