# Practice: Implementing a single neuron from scratch with NumPy
# Model:  z = w · x + b,   a = f(z)

import numpy as np


def weighted_sum(x, w, b):
    """Linear combination of inputs: z = w·x + b."""
    return np.dot(w, x) + b


def sigmoid(z):
    """Logistic activation: 1 / (1 + e^{-z})."""
    return 1.0 / (1.0 + np.exp(-z))


class Neuron:
    """A single neuron with randomly initialized weights and zero bias."""

    def __init__(self, n_inputs, seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(loc=0.0, scale=0.1, size=n_inputs)
        self.b = 0.0

    def forward(self, x):
        """Return the neuron output a = sigmoid(w·x + b) for a single input vector x."""
        if x.shape != self.w.shape:
            raise ValueError(f"Expected input shape {self.w.shape}, got {x.shape}")
        self.z = weighted_sum(x, self.w, self.b)
        self.a = sigmoid(self.z)
        return self.a


if __name__ == "__main__":
    # 1. Manual calculation from README (section 4)
    x = np.array([1.0, 2.0, 3.0])
    w = np.array([0.5, -1.0, 0.25])
    b = 0.5

    z = weighted_sum(x, w, b)
    a = sigmoid(z)
    print(f"z = w·x + b = {z:.4f}   (expected -0.25)")
    print(f"a = sigmoid(z) = {a:.4f} (expected 0.4378)")
    assert np.isclose(z, -0.25)
    assert np.isclose(a, 0.4378, atol=1e-4)

    # 2. Neuron class with random initialization
    neuron = Neuron(n_inputs=3, seed=42)
    print(f"\nInitial weights: {neuron.w}")
    print(f"Initial bias:    {neuron.b}")
    print(f"Output for x:    {neuron.forward(x):.4f}")

    # 3. Shape validation
    try:
        neuron.forward(np.array([1.0, 2.0]))
    except ValueError as err:
        print(f"\nCaught expected error: {err}")

    # 4. Effect of the bias on the same input
    for bias in [-2.0, 0.0, 2.0]:
        neuron.b = bias
        print(f"bias = {bias:+.1f} -> output = {neuron.forward(x):.4f}")
