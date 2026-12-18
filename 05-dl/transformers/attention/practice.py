# Practice: causal self-attention and cross-attention with masks.

import numpy as np
import torch
import torch.nn.functional as F


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def attention(q, k, v, mask=None):
    d_k = q.shape[-1]
    scores = q @ k.T / np.sqrt(d_k)
    if mask is not None:
        scores = scores + mask
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


def causal_mask(n: int) -> np.ndarray:
    """0 on and below the diagonal, -inf above it."""
    future = np.triu(np.ones((n, n), dtype=bool), k=1)
    return np.where(future, -np.inf, 0.0)


def main() -> None:
    rng = np.random.default_rng(0)
    n, d_model = 4, 8
    x = rng.normal(size=(n, d_model))
    w_q = rng.normal(size=(d_model, d_model))
    w_k = rng.normal(size=(d_model, d_model))
    w_v = rng.normal(size=(d_model, d_model))
    q, k, v = x @ w_q, x @ w_k, x @ w_v

    section("1. Self-attention without a mask")
    out, weights = attention(q, k, v)
    print("row sums:", np.round(weights.sum(axis=1), 3))
    assert np.allclose(weights.sum(axis=1), 1.0)

    section("2. Causal masked self-attention")
    out_causal, a_causal = attention(q, k, v, mask=causal_mask(n))
    print("causal attention weights:\n", np.round(a_causal, 3))
    future = np.triu(np.ones((n, n), dtype=bool), k=1)
    print("max weight on future positions:", a_causal[future].max())
    assert np.allclose(a_causal[future], 0.0)
    assert np.allclose(a_causal.sum(axis=1), 1.0)
    print("row sums:", np.round(a_causal.sum(axis=1), 3))

    section("3. Verification against torch.nn.functional.scaled_dot_product_attention")
    qt = torch.from_numpy(q)[None].float()
    kt = torch.from_numpy(k)[None].float()
    vt = torch.from_numpy(v)[None].float()
    ref_causal = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)[0].detach().numpy()
    ref_full = F.scaled_dot_product_attention(qt, kt, vt, is_causal=False)[0].detach().numpy()
    print(f"max abs error (causal): {np.max(np.abs(out_causal - ref_causal)):.2e}")
    assert np.allclose(out_causal, ref_causal, atol=1e-5)
    assert np.allclose(out, ref_full, atol=1e-5)
    print("matches PyTorch for both causal and non-causal attention.")

    section("4. Cross-attention: target queries over source keys/values")
    n_tgt, n_src = 3, 5
    tgt = rng.normal(size=(n_tgt, d_model))
    src = rng.normal(size=(n_src, d_model))
    q_c, k_c, v_c = tgt @ w_q, src @ w_k, src @ w_v
    out_c, a_c = attention(q_c, k_c, v_c)
    print(f"Q {q_c.shape}, K/V {k_c.shape} -> weights {a_c.shape}, output {out_c.shape}")
    assert a_c.shape == (n_tgt, n_src)
    assert out_c.shape == (n_tgt, d_model)
    assert np.allclose(a_c.sum(axis=1), 1.0)
    print("Transformer attention practice finished.")


if __name__ == "__main__":
    main()
