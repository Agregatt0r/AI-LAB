# Practice: embedding lookup from scratch, verified against torch.nn.Embedding.

import numpy as np
import torch


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def main() -> None:
    rng = np.random.default_rng(0)
    vocab, d_model = 10, 6
    table = rng.normal(size=(vocab, d_model))
    ids = np.array([3, 1, 4, 1, 5])

    section("1. Lookup vs one-hot matrix multiplication")
    lookup = table[ids]
    one_hot = np.eye(vocab)[ids] @ table
    print("ids:", ids)
    print("lookup shape:", lookup.shape)
    print(f"max |lookup - one_hot @ E| = {np.max(np.abs(lookup - one_hot)):.2e}")
    assert np.allclose(lookup, one_hot)

    section("2. Verification against torch.nn.Embedding")
    emb = torch.nn.Embedding(vocab, d_model)
    with torch.no_grad():
        emb.weight.copy_(torch.from_numpy(table))
        out = emb(torch.from_numpy(ids))
    err = np.max(np.abs(out.detach().numpy() - lookup))
    print(f"max abs error: {err:.2e}")
    assert np.allclose(out.detach().numpy(), lookup, atol=1e-6)

    section("3. Parameter count and scaling")
    print(f"vocab {vocab} x d_model {d_model} = {vocab * d_model} parameters")
    print(f"realistic: 32000 x 512 = {32000 * 512:,} parameters")
    scaled = lookup * np.sqrt(d_model)
    print(f"scaled embedding (x sqrt(d_model)): max |x| "
          f"{np.max(np.abs(lookup)):.3f} -> {np.max(np.abs(scaled)):.3f}")

    section("4. No positional information")
    same_id = np.array([2, 7, 2])
    vecs = table[same_id]
    same = np.allclose(vecs[0], vecs[2])
    print("token id 2 at positions 0 and 2 gets the same vector:", same)
    assert same
    print("Embeddings practice finished.")


if __name__ == "__main__":
    main()
