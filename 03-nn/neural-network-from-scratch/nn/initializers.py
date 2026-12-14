"""Weight initialization schemes (NumPy only)."""

from __future__ import annotations

import numpy as np


def xavier_uniform(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """Glorot uniform: U(-a, a), a = sqrt(6 / (fan_in + fan_out)). Suited to sigmoid/tanh."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


def he_normal(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """He normal: N(0, 2 / fan_in). Suited to ReLU."""
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))


INITIALIZERS = {
    "xavier": xavier_uniform,
    "he": he_normal,
}


def get_initializer(name: str):
    """Return an initializer function by name ('xavier' or 'he')."""
    if name not in INITIALIZERS:
        raise ValueError(f"Unknown initializer '{name}'. Choose from {sorted(INITIALIZERS)}")
    return INITIALIZERS[name]
