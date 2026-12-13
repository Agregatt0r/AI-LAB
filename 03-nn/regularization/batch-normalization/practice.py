# Practice: Batch Normalization forward pass in NumPy (concept first).
# Normalize each feature over the mini-batch, then scale and shift.

import numpy as np


def batchnorm_forward(Z, gamma, beta, eps=1e-5):
    mu = Z.mean(axis=0)
    var = Z.var(axis=0)
    Z_hat = (Z - mu) / np.sqrt(var + eps)
    out = gamma * Z_hat + beta
    return out, mu, var


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # Activations with a bad scale and offset: mean 5, std 10
    Z = rng.normal(loc=5.0, scale=10.0, size=(256, 4))
    gamma = np.ones(4)
    beta = np.zeros(4)

    out, mu, var = batchnorm_forward(Z, gamma, beta)
    print("Before BN: mean =", np.round(Z.mean(axis=0), 2), "std =", np.round(Z.std(axis=0), 2))
    print("After  BN: mean =", np.round(out.mean(axis=0), 3), "std =", np.round(out.std(axis=0), 3))
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(out.std(axis=0), 1.0, atol=1e-3)

    # gamma and beta can restore any scale and shift
    out2, _, _ = batchnorm_forward(Z, gamma=np.full(4, 2.0), beta=np.full(4, 3.0))
    assert np.allclose(out2.mean(axis=0), 3.0, atol=1e-6)
    assert np.allclose(out2.std(axis=0), 2.0, atol=1e-3)
    print("\ngamma and beta rescale and shift the normalized output as expected.")

    # Inference: running averages replace batch statistics
    momentum = 0.9
    run_mu = np.zeros(4)
    for _ in range(100):
        batch = rng.normal(loc=5.0, scale=10.0, size=(64, 4))
        _, mu_b, _ = batchnorm_forward(batch, gamma, beta)
        run_mu = momentum * run_mu + (1 - momentum) * mu_b
    print(f"Running mean after 100 batches (should be close to 5): {np.round(run_mu, 2)}")
    assert np.allclose(run_mu, 5.0, atol=1.0)
    print("Batch normalization checks passed.")
