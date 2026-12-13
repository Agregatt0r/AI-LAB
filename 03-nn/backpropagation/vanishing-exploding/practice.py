# Practice: Measure gradient norms per layer in a deep network with sigmoid vs ReLU.
# Shows vanishing (sigmoid + small init) and healthy flow (ReLU + He init).

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def relu(z):
    return np.maximum(0.0, z)


def run_deep_net(depth, width, act, init_scale_fn, seed=0):
    """Forward + backward through a deep dense net with MSE-like loss L = 0.5 * sum(A_L^2)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(8, width))
    Ws = [rng.normal(0.0, init_scale_fn(width), size=(width, width)) for _ in range(depth)]

    # Forward: cache Z and A for backward
    A = X
    caches = []
    for W in Ws:
        Z = A @ W
        A_next = act[0](Z)
        caches.append((A, Z))
        A = A_next

    # Gradient of L = 0.5 * sum(A_L^2) at the output
    G = A.copy()
    norms = []
    for W, (A_prev, Z) in zip(reversed(Ws), reversed(caches)):
        G = G * act[1](Z)            # through activation
        norms.append(np.linalg.norm(G) / np.sqrt(G.size))
        G = G @ W.T                  # to previous layer
    return list(reversed(norms))     # norms ordered from first layer to last


def sigmoid_d(z):
    s = sigmoid(z)
    return s * (1 - s)


def relu_d(z):
    return np.where(z > 0, 1.0, 0.0)


if __name__ == "__main__":
    depth, width = 10, 32

    sig_norms = run_deep_net(
        depth, width, (sigmoid, sigmoid_d),
        init_scale_fn=lambda d: np.sqrt(1.0 / d),  # Xavier-like scale
    )
    relu_norms = run_deep_net(
        depth, width, (relu, relu_d),
        init_scale_fn=lambda d: np.sqrt(2.0 / d),  # He initialization
    )

    print(f"{'layer':>5} {'sigmoid grad RMS':>20} {'ReLU grad RMS':>16}")
    for i, (s, r) in enumerate(zip(sig_norms, relu_norms), start=1):
        print(f"{i:>5} {s:>20.3e} {r:>16.3e}")

    ratio_sig = sig_norms[0] / sig_norms[-1]
    ratio_relu = relu_norms[0] / relu_norms[-1]
    print(f"\nSigmoid: first-layer / last-layer gradient = {ratio_sig:.3e} (vanishing)")
    print(f"ReLU:    first-layer / last-layer gradient = {ratio_relu:.3f} (stable)")
    assert ratio_sig < 0.1
    assert 0.1 < ratio_relu < 10

    # Exploding example: large weights with ReLU
    big_norms = run_deep_net(
        depth, width, (relu, relu_d),
        init_scale_fn=lambda d: 2.0 * np.sqrt(2.0 / d),  # too-large init
    )
    print(f"\nLarge-weight ReLU: first-layer / last-layer = {big_norms[0] / big_norms[-1]:.3e} (exploding)")
    assert big_norms[0] / big_norms[-1] > 10

    # Gradient clipping example
    def clip(g, max_norm):
        n = np.linalg.norm(g)
        return g * min(1.0, max_norm / n) if n > 0 else g

    g = np.full(100, 10.0)
    gc = clip(g, max_norm=1.0)
    print(f"\nClipped gradient norm: {np.linalg.norm(gc):.3f} (max 1.0)")
    assert np.isclose(np.linalg.norm(gc), 1.0)
    print("Vanishing / exploding gradient checks passed.")
