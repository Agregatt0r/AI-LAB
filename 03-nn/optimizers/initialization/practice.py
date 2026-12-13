# Practice: Weight initialization (Xavier, He), its effect on activation variance,
# and gradient clipping by norm.

import numpy as np


def xavier_normal(d_in, d_out, rng):
    return rng.normal(0.0, np.sqrt(2.0 / (d_in + d_out)), size=(d_in, d_out))


def he_normal(d_in, d_out, rng):
    return rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_out))


def naive_normal(d_in, d_out, rng, std=1.0):
    return rng.normal(0.0, std, size=(d_in, d_out))


def clip_by_norm(grad, max_norm):
    norm = np.linalg.norm(grad)
    if norm > max_norm:
        return grad * (max_norm / norm)
    return grad


def forward_std_through_layers(init_fn, act, depth=10, width=256, seed=0):
    """Standard deviation of activations after each layer (ReLU or tanh)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(64, width))
    stds = []
    for _ in range(depth):
        W = init_fn(width, width, rng)
        A = act(A @ W)
        stds.append(A.std())
    return stds


if __name__ == "__main__":
    relu = lambda z: np.maximum(0.0, z)

    # 1. Zero init: all neurons identical
    W0 = np.zeros((3, 4))
    X = np.random.default_rng(0).normal(size=(5, 3))
    out = X @ W0
    assert np.all(out == 0.0)
    print("Zero init: all neurons output 0, identical and unable to differentiate.")

    # 2. Activation scale through 10 ReLU layers (width 256)
    # Per-layer factor ~ sqrt(width * std^2 / 2): too small std vanishes, too large explodes.
    small = forward_std_through_layers(lambda a, b, r: naive_normal(a, b, r, std=0.01), relu)
    large = forward_std_through_layers(lambda a, b, r: naive_normal(a, b, r, std=0.5), relu)
    he = forward_std_through_layers(he_normal, relu)
    print(f"\nafter 10 ReLU layers:")
    print(f"  naive std=0.01 -> activation std = {small[-1]:.2e} (vanishes)")
    print(f"  naive std=0.5  -> activation std = {large[-1]:.2e} (explodes)")
    print(f"  He init        -> activation std = {he[-1]:.3f} (stable)")
    assert small[-1] < 1e-3
    assert large[-1] > 1e3
    assert 0.1 < he[-1] < 10

    # 3. Xavier vs He for tanh (both stay bounded)
    tanh = np.tanh
    xav = forward_std_through_layers(xavier_normal, tanh)
    print(f"\nXavier + tanh after 10 layers: activation std = {xav[-1]:.3f}")
    assert 0.05 < xav[-1] < 1.0

    # 4. Gradient clipping
    g = np.array([3.0, 4.0])  # norm = 5
    gc = clip_by_norm(g, max_norm=1.0)
    print(f"\nGradient norm before clip: {np.linalg.norm(g):.2f}, after: {np.linalg.norm(gc):.2f}")
    assert np.isclose(np.linalg.norm(gc), 1.0)
    assert np.allclose(gc / np.linalg.norm(gc), g / np.linalg.norm(g))  # direction kept

    small = np.array([0.1, 0.1])
    assert np.array_equal(clip_by_norm(small, 1.0), small)  # below threshold: unchanged
    print("Initialization and gradient clipping checks passed.")
