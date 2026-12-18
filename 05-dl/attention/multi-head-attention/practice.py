# Practice: multi-head self-attention from scratch, verified against PyTorch.

import numpy as np
import torch
import torch.nn.functional as F


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def multi_head_attention(x, w_q, w_k, w_v, w_o, n_heads):
    """x: (n, d_model).
    w_q, w_k, w_v: (n_heads, d_model, d_k) with d_k = d_model // n_heads.
    w_o: (d_model, d_model).
    Returns output (n, d_model) and per-head attention weights."""
    d_k = x.shape[1] // n_heads
    heads, weights = [], []
    for i in range(n_heads):
        q, k, v = x @ w_q[i], x @ w_k[i], x @ w_v[i]
        a = softmax(q @ k.T / np.sqrt(d_k), axis=-1)
        heads.append(a @ v)
        weights.append(a)
    concat = np.concatenate(heads, axis=-1)  # (n, d_model)
    return concat @ w_o, weights


def main() -> None:
    rng = np.random.default_rng(0)
    n, d_model, n_heads = 6, 16, 4
    d_k = d_model // n_heads
    x = rng.normal(size=(n, d_model))
    w_q = rng.normal(size=(n_heads, d_model, d_k))
    w_k = rng.normal(size=(n_heads, d_model, d_k))
    w_v = rng.normal(size=(n_heads, d_model, d_k))
    w_o = rng.normal(size=(d_model, d_model))

    section("1. Multi-head attention from scratch")
    out, weights = multi_head_attention(x, w_q, w_k, w_v, w_o, n_heads)
    print(f"input {x.shape} -> output {out.shape}, heads={n_heads}, d_k={d_k}")
    for i, a in enumerate(weights):
        print(f"head {i} attention row 0: {np.round(a[0], 3)}")
    assert out.shape == (n, d_model)
    assert all(np.allclose(a.sum(axis=1), 1.0) for a in weights)
    print("heads learn different attention patterns:",
          not np.allclose(weights[0], weights[1]))

    section("2. Verification against PyTorch per-head SDPA")
    head_outs = []
    for i in range(n_heads):
        q = torch.from_numpy(x @ w_q[i])[None].float()
        k = torch.from_numpy(x @ w_k[i])[None].float()
        v = torch.from_numpy(x @ w_v[i])[None].float()
        head_outs.append(F.scaled_dot_product_attention(q, k, v)[0].detach().numpy())
    ref = np.concatenate(head_outs, axis=-1) @ w_o
    err = np.max(np.abs(out - ref))
    print(f"max abs error: {err:.2e}")
    assert np.allclose(out, ref, atol=1e-5)

    section("3. Parameter counting")
    head_params = n_heads * (3 * d_model * d_k)
    print(f"Q/K/V projections: {n_heads} heads x 3 x {d_model} x {d_k} = {head_params}")
    print(f"single full-width head: 3 x {d_model} x {d_model} = {3 * d_model * d_model}")
    assert head_params == 3 * d_model * d_model
    print(f"output projection W_O: {d_model * d_model}")
    print("Multi-head attention practice finished.")


if __name__ == "__main__":
    main()
