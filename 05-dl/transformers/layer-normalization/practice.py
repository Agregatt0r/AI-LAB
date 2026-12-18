# Practice: layer normalization from scratch, verified against torch.nn.LayerNorm.

import numpy as np
import torch


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def layer_norm(x, gamma, beta, eps=1e-5):
    """Normalize over the last axis (features) of x."""
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)  # population variance
    x_hat = (x - mu) / np.sqrt(var + eps)
    return gamma * x_hat + beta


def main() -> None:
    rng = np.random.default_rng(0)
    n, d = 4, 8
    x = rng.normal(loc=2.0, scale=3.0, size=(n, d))

    section("1. LayerNorm from scratch")
    gamma, beta = np.ones(d), np.zeros(d)
    y = layer_norm(x, gamma, beta)
    print("per-token mean after LN:", np.round(y.mean(axis=-1), 6))
    print("per-token std  after LN:", np.round(y.std(axis=-1), 6))
    assert np.allclose(y.mean(axis=-1), 0.0, atol=1e-6)
    assert np.allclose(y.std(axis=-1), 1.0, atol=1e-5)

    section("2. Verification against torch.nn.LayerNorm")
    ln = torch.nn.LayerNorm(d, eps=1e-5)
    with torch.no_grad():
        ln.weight.copy_(torch.from_numpy(gamma))
        ln.bias.copy_(torch.from_numpy(beta))
        ref = ln(torch.from_numpy(x).float()).detach().numpy()
    err = np.max(np.abs(y - ref))
    print(f"max abs error: {err:.2e}")
    assert np.allclose(y, ref, atol=1e-5)

    section("3. Learned gamma and beta")
    g = rng.uniform(0.5, 2.0, size=d)
    b = rng.uniform(-1.0, 1.0, size=d)
    y2 = layer_norm(x, g, b)
    ln2 = torch.nn.LayerNorm(d, eps=1e-5)
    with torch.no_grad():
        ln2.weight.copy_(torch.from_numpy(g))
        ln2.bias.copy_(torch.from_numpy(b))
        ref2 = ln2(torch.from_numpy(x).float()).detach().numpy()
    print(f"max abs error with learned affine: {np.max(np.abs(y2 - ref2)):.2e}")
    assert np.allclose(y2, ref2, atol=1e-5)

    section("4. Shift and scale invariance")
    shifted = layer_norm(x + 5.0, gamma, beta)
    scaled = layer_norm(x * 10.0, gamma, beta)
    print(f"max change after +5 shift  : {np.max(np.abs(shifted - y)):.2e}")
    print(f"max change after x10 scale : {np.max(np.abs(scaled - y)):.2e}")
    assert np.allclose(shifted, y, atol=1e-5)
    assert np.allclose(scaled, y, atol=1e-5)
    print("Layer normalization practice finished.")


if __name__ == "__main__":
    main()
