# Practice: Dropout implemented from scratch as a mini-framework layer.
# Inverted dropout: mask in training, scale by 1/(1-p), identity at inference.

import numpy as np


class Dropout:
    def __init__(self, p=0.5, seed=0):
        if not 0.0 <= p < 1.0:
            raise ValueError("Dropout probability p must be in [0, 1)")
        self.p = p
        self.training = True
        self.rng = np.random.default_rng(seed)
        self.mask = None

    def forward(self, A):
        if not self.training or self.p == 0.0:
            self.mask = None
            return A
        self.mask = (self.rng.random(A.shape) >= self.p).astype(float) / (1.0 - self.p)
        return A * self.mask

    def backward(self, dA):
        if self.mask is None:
            return dA
        return dA * self.mask


if __name__ == "__main__":
    A = np.ones((1000, 50))

    # 1. Training mode: about p of units are dropped, the rest are scaled up
    drop = Dropout(p=0.3, seed=1)
    out = drop.forward(A)
    dropped_fraction = np.mean(out == 0.0)
    print(f"Dropped fraction: {dropped_fraction:.3f} (expected ~0.300)")
    assert abs(dropped_fraction - 0.3) < 0.02

    # 2. Inverted scaling keeps the expected activation equal to the original
    print(f"Mean activation (train): {out.mean():.3f} (expected ~1.000)")
    assert abs(out.mean() - 1.0) < 0.02

    # 3. Inference mode: identity
    drop.training = False
    assert np.array_equal(drop.forward(A), A)
    print("Inference mode: output equals input.")

    # 4. Backward: gradient uses the same mask and scale
    drop.training = True
    out = drop.forward(A)
    dA = np.ones_like(A)
    dX = drop.backward(dA)
    assert np.array_equal(dX == 0.0, out == 0.0)              # dropped units get zero gradient
    assert np.allclose(dX[out != 0.0], 1.0 / (1.0 - 0.3))     # kept units get scaled gradient
    print("Backward pass: dropped units have zero gradient, kept units are scaled.")

    # 5. Invalid probability
    try:
        Dropout(p=1.0)
    except ValueError as err:
        print(f"Caught expected error: {err}")
    print("Dropout checks passed.")
