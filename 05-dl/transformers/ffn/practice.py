# Practice: position-wise feed-forward network, verified against PyTorch.

import numpy as np
import torch
import torch.nn as nn


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def relu(x):
    return np.maximum(0.0, x)


def ffn(x, w1, b1, w2, b2):
    """x: (n, d_model), w1: (d_model, d_ff), w2: (d_ff, d_model)."""
    return relu(x @ w1 + b1) @ w2 + b2


def main() -> None:
    rng = np.random.default_rng(0)
    n, d_model, d_ff = 4, 8, 32
    x = rng.normal(size=(n, d_model))
    w1 = rng.normal(scale=0.3, size=(d_model, d_ff))
    b1 = rng.normal(scale=0.1, size=(d_ff,))
    w2 = rng.normal(scale=0.3, size=(d_ff, d_model))
    b2 = rng.normal(scale=0.1, size=(d_model,))

    section("1. FFN from scratch")
    out = ffn(x, w1, b1, w2, b2)
    print(f"input {x.shape} -> hidden {d_ff} -> output {out.shape}")
    assert out.shape == (n, d_model)

    section("2. Verification against torch.nn")
    torch_ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
    with torch.no_grad():
        torch_ffn[0].weight.copy_(torch.from_numpy(w1.T))
        torch_ffn[0].bias.copy_(torch.from_numpy(b1))
        torch_ffn[2].weight.copy_(torch.from_numpy(w2.T))
        torch_ffn[2].bias.copy_(torch.from_numpy(b2))
        ref = torch_ffn(torch.from_numpy(x).float()).detach().numpy()
    err = np.max(np.abs(out - ref))
    print(f"max abs error: {err:.2e}")
    assert np.allclose(out, ref, atol=1e-5)

    section("3. Position-wise independence")
    x2 = x.copy()
    x2[0] += 100.0
    out2 = ffn(x2, w1, b1, w2, b2)
    print(f"max change in other tokens: {np.max(np.abs(out2[1:] - out[1:])):.2e}")
    assert np.allclose(out2[1:], out[1:])
    print("each token goes through the same FFN independently (no mixing across positions).")

    section("4. Parameter count")
    params = 2 * d_model * d_ff + d_ff + d_model
    torch_params = sum(p.numel() for p in torch_ffn.parameters())
    print(f"d_model={d_model}, d_ff={d_ff} -> {params} params (torch: {torch_params})")
    assert params == torch_params
    print(f"canonical 512->2048->512: {2 * 512 * 2048 + 2048 + 512:,} params")
    print("FFN practice finished.")


if __name__ == "__main__":
    main()
