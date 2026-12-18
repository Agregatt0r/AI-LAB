# Practice: scaled dot-product self-attention, verified with PyTorch.

import numpy as np
import torch
import torch.nn.functional as F


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def self_attention(x, w_q, w_k, w_v):
    """x: (n, d_model); weights (d_model, d_k) -> output (n, d_k) and weights."""
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    d_k = q.shape[-1]
    scores = q @ k.T / np.sqrt(d_k)
    attn = softmax(scores, axis=-1)
    return attn @ v, attn


def main() -> None:
    rng = np.random.default_rng(0)
    n, d_model = 5, 8

    section("1. Self-attention from scratch")
    x = rng.normal(size=(n, d_model))
    w_q = rng.normal(size=(d_model, d_model))
    w_k = rng.normal(size=(d_model, d_model))
    w_v = rng.normal(size=(d_model, d_model))
    out, attn = self_attention(x, w_q, w_k, w_v)
    print("attention weights (rows sum to 1):\n", np.round(attn, 3))
    print("row sums:", np.round(attn.sum(axis=1), 3))
    print("output shape:", out.shape)
    assert np.allclose(attn.sum(axis=1), 1.0)

    section("2. Verification against PyTorch scaled_dot_product_attention")
    q = torch.from_numpy(x @ w_q)[None].float()  # (1, n, d_k)
    k = torch.from_numpy(x @ w_k)[None].float()
    v = torch.from_numpy(x @ w_v)[None].float()
    ref = F.scaled_dot_product_attention(q, k, v)[0].detach().numpy()
    err = np.max(np.abs(out - ref))
    print(f"max abs error: {err:.2e}")
    assert np.allclose(out, ref, atol=1e-5)

    section("3. Why scale by sqrt(d_k): softmax saturation")
    for d in [4, 16, 64, 256]:
        qv = rng.normal(size=(1, d))
        kv = rng.normal(size=(10, d))
        raw = softmax(qv @ kv.T)
        scaled = softmax(qv @ kv.T / np.sqrt(d))
        ent_raw = -(raw * np.log(raw + 1e-12)).sum()
        ent_scaled = -(scaled * np.log(scaled + 1e-12)).sum()
        print(f"d_k={d:>3}: max weight raw={raw.max():.3f} scaled={scaled.max():.3f} | "
              f"entropy raw={ent_raw:.2f} scaled={ent_scaled:.2f}")
    print("Without scaling, large d_k pushes softmax toward one-hot.")

    section("4. Permutation equivariance")
    perm = rng.permutation(n)
    out_perm, _ = self_attention(x[perm], w_q, w_k, w_v)
    err_perm = np.max(np.abs(out[perm] - out_perm))
    print(f"max |out[perm] - out_permuted| = {err_perm:.2e}")
    assert np.allclose(out[perm], out_perm, atol=1e-6)
    print("Self-attention practice finished.")


if __name__ == "__main__":
    main()
