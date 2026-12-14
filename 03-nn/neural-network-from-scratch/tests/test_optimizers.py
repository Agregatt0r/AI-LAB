import numpy as np
import pytest

from nn.optimizers import SGD, Adam


def test_sgd_plain_update():
    p = np.array([1.0, -2.0])
    g = np.array([0.5, 0.5])
    SGD(lr=0.1).step([p], [g])
    assert np.allclose(p, [0.95, -2.05])


def test_sgd_momentum_accumulates_velocity():
    p = np.array([0.0])
    opt = SGD(lr=1.0, momentum=0.5)
    g = np.array([1.0])
    opt.step([p], [g])          # v = 1,   p = -1
    assert np.allclose(p, [-1.0])
    opt.step([p], [g])          # v = 1.5, p = -2.5
    assert np.allclose(p, [-2.5])


def test_adam_first_step_is_lr_times_sign():
    # With bias correction, the first Adam step is lr * g / (|g| + eps) ~ lr * sign(g).
    p = np.array([1.0])
    Adam(lr=0.1).step([p], [np.array([2.0])])
    assert np.isclose(p[0], 0.9, atol=1e-6)


def test_adam_matches_reference_formula_for_two_steps():
    lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
    p_ref = np.array([0.5])
    m = v = 0.0
    p = np.array([0.5])
    opt = Adam(lr=lr, beta1=b1, beta2=b2, eps=eps)
    for t, g_val in enumerate([0.3, -0.1], start=1):
        g = np.array([g_val])
        m = b1 * m + (1 - b1) * g_val
        v = b2 * v + (1 - b2) * g_val ** 2
        p_ref = p_ref - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        opt.step([p], [g])
    assert np.allclose(p, p_ref)


def test_optimizers_minimize_quadratic():
    for opt in (SGD(lr=0.1, momentum=0.9), Adam(lr=0.05)):
        w = np.array([5.0, -3.0])
        for _ in range(500):
            opt.step([w], [2 * w])  # gradient of ||w||^2
        assert np.linalg.norm(w) < 1e-2


def test_invalid_hyperparameters_raise():
    with pytest.raises(ValueError):
        SGD(lr=0)
    with pytest.raises(ValueError):
        SGD(lr=0.1, momentum=1.0)
    with pytest.raises(ValueError):
        Adam(lr=-1)
    with pytest.raises(ValueError):
        SGD(lr=0.1).step([np.ones(2)], [])
