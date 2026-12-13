# Practice: ReLU and Leaky ReLU, with derivatives and a dead-ReLU demonstration

import numpy as np


def relu(z):
    return np.maximum(0.0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def leaky_relu(z, alpha=0.01):
    return np.where(z > 0, z, alpha * z)


def leaky_relu_derivative(z, alpha=0.01):
    return np.where(z > 0, 1.0, alpha)


if __name__ == "__main__":
    z = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])

    print("z:              ", z)
    print("ReLU(z):        ", relu(z))
    print("ReLU'(z):       ", relu_derivative(z))
    print("LeakyReLU(z):   ", leaky_relu(z))
    print("LeakyReLU'(z):  ", leaky_relu_derivative(z))

    assert np.array_equal(relu(z), [0.0, 0.0, 0.0, 1.0, 3.0])
    assert np.array_equal(relu_derivative(z), [0.0, 0.0, 0.0, 1.0, 1.0])
    assert np.allclose(leaky_relu(z), [-0.03, -0.01, 0.0, 1.0, 3.0])
    assert np.allclose(leaky_relu_derivative(z), [0.01, 0.01, 0.01, 1.0, 1.0])

    # Dead ReLU demo: a neuron with a large negative bias
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 1.0, size=(200, 2))  # all inputs are positive
    w = np.array([0.5, 0.5])

    for b in [0.0, -5.0]:
        z_neuron = X @ w + b
        active_fraction = np.mean(z_neuron > 0)
        print(f"\nbias={b:+.1f}: fraction of examples with z > 0 = {active_fraction:.2f}")
        # Gradient of the neuron w.r.t. its weights is only nonzero where z > 0
        grad_mask = relu_derivative(z_neuron)
        print(f"  examples that pass gradient: {int(grad_mask.sum())} / {len(X)}")

    # With bias -5 almost all z < 0, so the neuron is (nearly) dead
    assert np.mean(X @ w - 5.0 > 0) == 0.0
    print("\nWith a large negative bias the neuron is dead: no gradient flows.")

    # Leaky ReLU keeps a small gradient for the same dead neuron
    z_dead = X @ w - 5.0
    print(f"Leaky ReLU gradient for dead inputs: {leaky_relu_derivative(z_dead).mean():.2f}")
