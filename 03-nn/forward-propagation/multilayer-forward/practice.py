# Practice: Multilayer forward pass with arbitrary depth and activation support.
# Shapes are traced and checked at every layer.

import numpy as np


def relu(z):
    return np.maximum(0.0, z)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def identity(z):
    return z


ACTIVATIONS = {"relu": relu, "sigmoid": sigmoid, "identity": identity}


class MLP:
    """Fully connected network: list of layer sizes and one activation name per layer."""

    def __init__(self, layer_sizes, activations, seed=0):
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("Need one activation per weight layer")
        for name in activations:
            if name not in ACTIVATIONS:
                raise ValueError(f"Unknown activation: {name}")
        rng = np.random.default_rng(seed)
        self.activations = activations
        self.weights = []
        self.biases = []
        for d_in, d_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.weights.append(rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_out)))
            self.biases.append(np.zeros(d_out))

    def forward(self, X, verbose=False):
        if X.ndim != 2 or X.shape[1] != self.weights[0].shape[0]:
            raise ValueError(f"Expected input (N, {self.weights[0].shape[0]}), got {X.shape}")
        A = X
        if verbose:
            print(f"input A0: {A.shape}")
        for l, (W, b, act) in enumerate(zip(self.weights, self.biases, self.activations), start=1):
            Z = A @ W + b
            A = ACTIVATIONS[act](Z)
            if verbose:
                print(f"layer {l}: W {W.shape} -> Z {Z.shape} -> A {A.shape} ({act})")
        return A


if __name__ == "__main__":
    # 1. Architecture [4 -> 8 -> 5 -> 3] with ReLU, ReLU, sigmoid
    net = MLP([4, 8, 5, 3], ["relu", "relu", "sigmoid"], seed=0)
    X = np.random.default_rng(1).normal(size=(10, 4))  # batch of 10
    Y = net.forward(X, verbose=True)
    print(f"\nOutput shape: {Y.shape}")
    assert Y.shape == (10, 3)
    assert np.all((Y > 0) & (Y < 1))  # sigmoid output

    # 2. Parameter count
    n_params = sum(W.size + b.size for W, b in zip(net.weights, net.biases))
    expected = (4 * 8 + 8) + (8 * 5 + 5) + (5 * 3 + 3)
    print(f"Parameters: {n_params} (expected {expected})")
    assert n_params == expected

    # 3. Batch independence: each row is processed the same way as a single example
    single = net.forward(X[:1])
    assert np.allclose(single, Y[:1])
    print("Single example output equals the first row of the batch output.")

    # 4. Shape error detection
    for bad in [np.ones((2, 3)), np.ones(4)]:
        try:
            net.forward(bad)
        except ValueError as err:
            print(f"Caught expected error: {err}")

    # 5. Unknown activation / wrong activation count
    for args in [(["relu"], [4, 8, 3]), (["swish", "relu"], [4, 8, 3])]:
        try:
            MLP(args[1], args[0])
        except ValueError as err:
            print(f"Caught expected error: {err}")
    print("\nMultilayer forward pass checks passed.")
