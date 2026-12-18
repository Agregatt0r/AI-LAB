# Practice: query/key/value as a soft dictionary lookup (NumPy).

import numpy as np


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def attention(q, k, v):
    """q: (d_k,) or (m, d_k); k: (n, d_k); v: (n, d_v)
    -> output (d_v,) or (m, d_v), plus scores and weights."""
    q = np.atleast_2d(q)
    scores = q @ k.T                     # (m, n)
    weights = softmax(scores, axis=-1)   # (m, n)
    out = weights @ v                    # (m, d_v)
    return out, scores, weights


def main() -> None:
    section("1. Toy retrieval: keys, values, and a query")
    # 3 "memory slots": each key is a 2D pattern, each value a 3D vector.
    keys = np.array([[1.0, 0.0],    # slot 0: matches queries along x
                     [0.0, 1.0],    # slot 1: matches queries along y
                     [1.0, 1.0]])   # slot 2: matches diagonal queries
    values = np.array([[10.0, 0.0, 0.0],
                       [0.0, 20.0, 0.0],
                       [0.0, 0.0, 30.0]])
    query = np.array([1.0, 0.1])
    out, scores, weights = attention(query, keys, values)
    print("query       :", query)
    print("scores q·k  :", np.round(scores[0], 3))
    print("weights     :", np.round(weights[0], 3))
    print("output      :", np.round(out[0], 3))
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0)

    section("2. Output is a convex combination of the values")
    recon = weights[0] @ values
    print("weighted sum of values:", np.round(recon, 3))
    assert np.allclose(recon, out[0])
    print("weights non-negative:", bool(np.all(weights >= 0)),
          "| sum =", float(weights.sum()))

    section("3. A different query selects a different value")
    for q in [np.array([0.0, 1.0]), np.array([1.0, 1.0])]:
        o, _, w = attention(q, keys, values)
        print(f"query {q} -> weights {np.round(w[0], 3)} -> output {np.round(o[0], 3)}")
    print("Query/Key/Value practice finished.")


if __name__ == "__main__":
    main()
