# Practice: Vectors, matrices, matmul shapes, and a manual example

import numpy as np


if __name__ == "__main__":
    # 1. Manual example from README
    X = np.array([[1.0, 2.0],
                  [3.0, 4.0]])
    W = np.array([[0.5, -1.0],
                  [1.0, 0.0]])
    Z = X @ W
    expected = np.array([[2.5, -1.0],
                         [5.5, -3.0]])
    print("X @ W =\n", Z)
    assert np.allclose(Z, expected)

    # 2. Matmul is not commutative (shape rules)
    print(f"\nX @ W shape: {(X @ W).shape}")
    print(f"W @ X values equal X @ W? {np.allclose(W @ X, X @ W)}")
    assert not np.allclose(W @ X, X @ W)

    # 3. Shape mismatch raises an error
    try:
        _ = np.ones((2, 3)) @ np.ones((2, 3))
    except ValueError as err:
        print(f"Shape mismatch caught: {err}")

    # 4. Each output entry is a dot product of a row of X and a column of W
    i, j = 1, 0
    manual = sum(X[i, k] * W[k, j] for k in range(X.shape[1]))
    print(f"\nZ[{i},{j}] via loop = {manual}, via matmul = {Z[i, j]}")
    assert np.isclose(manual, Z[i, j])

    # 5. Batch of N examples vs single example
    rng = np.random.default_rng(0)
    batch = rng.normal(size=(5, 3))   # N = 5, d_in = 3
    single = batch[0]                 # shape (3,)
    W_layer = rng.normal(size=(3, 4)) # d_in = 3, d_out = 4
    print(f"\nbatch shape {batch.shape} @ W {W_layer.shape} -> {(batch @ W_layer).shape}")
    print(f"single shape {single.shape} @ W {W_layer.shape} -> {(single @ W_layer).shape}")
    assert np.allclose((batch @ W_layer)[0], single @ W_layer)
    print("Batch row 0 equals single-example result.")
