# Practice: Plot activations and their derivatives with Matplotlib,
# and show how derivative magnitude affects gradient propagation through layers.
# Output image: activation_functions.png (saved next to this file)

import os

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: save to file, no window
import matplotlib.pyplot as plt
import numpy as np


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_d(z):
    s = sigmoid(z)
    return s * (1 - s)


def tanh_d(z):
    return 1 - np.tanh(z) ** 2


def relu(z):
    return np.maximum(0.0, z)


def relu_d(z):
    return np.where(z > 0, 1.0, 0.0)


def leaky_relu(z, a=0.01):
    return np.where(z > 0, z, a * z)


def leaky_relu_d(z, a=0.01):
    return np.where(z > 0, 1.0, a)


def gradient_through_layers(local_derivative, depth=10, z=0.5):
    """Product of identical local derivatives over `depth` layers (weights = 1)."""
    return local_derivative(z) ** depth


if __name__ == "__main__":
    z = np.linspace(-6, 6, 400)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.suptitle("Activation functions and their derivatives")

    axes[0, 0].plot(z, sigmoid(z), label="sigmoid")
    axes[0, 0].plot(z, np.tanh(z), label="tanh")
    axes[0, 0].set_title("Sigmoid vs Tanh")
    axes[0, 0].legend()

    axes[0, 1].plot(z, sigmoid_d(z), label="sigmoid'")
    axes[0, 1].plot(z, tanh_d(z), label="tanh'")
    axes[0, 1].set_title("Derivatives: saturation at |z| large")
    axes[0, 1].legend()

    axes[1, 0].plot(z, relu(z), label="ReLU")
    axes[1, 0].plot(z, leaky_relu(z), label="Leaky ReLU")
    axes[1, 0].set_title("ReLU vs Leaky ReLU")
    axes[1, 0].legend()

    axes[1, 1].plot(z, relu_d(z), label="ReLU'")
    axes[1, 1].plot(z, leaky_relu_d(z), label="Leaky ReLU'")
    axes[1, 1].set_title("ReLU derivatives: no saturation for z > 0")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xlabel("z")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "activation_functions.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved plot to {out_path}")

    # Vanishing gradient demo: multiply local derivatives over 10 layers
    print("\nGradient factor after 10 layers (weights = 1, z = 0.5):")
    print(f"  sigmoid: {gradient_through_layers(sigmoid_d):.2e}")
    print(f"  tanh:    {gradient_through_layers(tanh_d):.2e}")
    print(f"  ReLU:    {gradient_through_layers(relu_d):.2e}")

    assert gradient_through_layers(sigmoid_d) < 1e-3
    assert gradient_through_layers(relu_d) == 1.0
    print("\nSigmoid gradients vanish with depth; ReLU keeps them at 1.")
