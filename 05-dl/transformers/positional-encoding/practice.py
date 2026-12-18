# Practice: sinusoidal positional encoding (NumPy + matplotlib).

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def sinusoidal_pe(n_positions: int, d_model: int) -> np.ndarray:
    pe = np.zeros((n_positions, d_model))
    position = np.arange(n_positions)[:, None]          # (n, 1)
    i = np.arange(d_model // 2)[None, :]                # (1, d/2)
    angles = position / (10000 ** (2 * i / d_model))    # (n, d/2)
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe


def main() -> None:
    section("1. Sinusoidal positional encoding")
    n, d = 6, 8
    pe = sinusoidal_pe(n, d)
    print("PE shape:", pe.shape)
    print("first 2 rows:\n", np.round(pe[:2], 3))
    # Hand check: pos=0, dim=0 -> sin(0)=0 ; dim=1 -> cos(0)=1
    print("pos=0, dim0 (sin 0):", pe[0, 0], "| dim1 (cos 0):", pe[0, 1])
    assert np.isclose(pe[0, 0], 0.0) and np.isclose(pe[0, 1], 1.0)
    # pos=1, dim=0 -> sin(1) ; dim=1 -> cos(1)
    assert np.isclose(pe[1, 0], np.sin(1.0)) and np.isclose(pe[1, 1], np.cos(1.0))
    bounded = np.all(np.abs(pe) <= 1.0)
    print("values bounded in [-1, 1]:", bounded)
    assert bounded

    section("2. Plot the encoding matrix")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    big = sinusoidal_pe(64, 64)
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(big, aspect="auto", cmap="viridis")
    ax.set_xlabel("dimension")
    ax.set_ylabel("position")
    ax.set_title("Sinusoidal positional encoding (64 positions, 64 dims)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "positional_encoding.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)

    section("3. Similarity depends on relative distance")
    big = sinusoidal_pe(50, 64)
    big = big / np.linalg.norm(big, axis=1, keepdims=True)
    q = big[10]
    for offset in [0, 1, 5, 10, 25]:
        sim = float(q @ big[10 + offset])
        print(f"offset {offset:>2}: cosine similarity = {sim:.3f}")

    section("4. Same token at different positions becomes distinguishable")
    d_model = 8
    token_vec = np.ones(d_model) * 0.5  # embedding of one token id
    seq = np.array([1, 1, 1])            # the same token repeated at 3 positions
    emb = np.tile(token_vec, (len(seq), 1))
    before = emb.copy()
    after = emb + sinusoidal_pe(len(seq), d_model)
    print("rows identical without PE:", np.allclose(before[0], before[1]))
    print("rows identical after +PE:", np.allclose(after[0], after[1]))
    assert np.allclose(before[0], before[1])
    assert not np.allclose(after[0], after[1])
    print("Positional encoding practice finished.")


if __name__ == "__main__":
    main()
