import numpy as np
import pytest

from nn.losses import BCELoss, CrossEntropyLoss, MSELoss
from nn.utils import numerical_gradient


def test_mse_known_value_and_gradient():
    loss = MSELoss()
    pred = np.array([2.5, 0.0, 2.0])
    target = np.array([3.0, -1.0, 2.0])
    assert np.isclose(loss.forward(pred, target), 0.41666667, atol=1e-6)
    grad = loss.backward()
    assert np.allclose(grad, 2 * (pred - target) / 3)


def test_mse_gradient_matches_numerical():
    rng = np.random.default_rng(0)
    pred = rng.normal(size=(5, 2))
    target = rng.normal(size=(5, 2))
    loss = MSELoss()

    def f():
        return loss.forward(pred, target)

    loss.forward(pred, target)
    assert np.allclose(loss.backward(), numerical_gradient(f, pred), atol=1e-6)


def test_bce_known_values():
    loss = BCELoss()
    assert np.isclose(loss.forward(np.array([0.9]), np.array([1.0])), 0.1053605, atol=1e-6)
    assert np.isclose(loss.forward(np.array([0.1]), np.array([1.0])), 2.3025851, atol=1e-6)


def test_bce_gradient_matches_numerical():
    rng = np.random.default_rng(1)
    pred = rng.uniform(0.05, 0.95, size=(6, 1))
    target = rng.integers(0, 2, size=(6, 1)).astype(float)
    loss = BCELoss()

    def f():
        return loss.forward(pred, target)

    loss.forward(pred, target)
    assert np.allclose(loss.backward(), numerical_gradient(f, pred), atol=1e-5)


def test_bce_is_finite_at_extremes():
    loss = BCELoss()
    value = loss.forward(np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    assert np.isfinite(value)


def test_cross_entropy_known_value_with_labels_and_onehot():
    logits = np.array([[2.0, 0.5, -1.0], [0.1, 0.2, 3.0]])
    labels = np.array([0, 2])
    onehot = np.eye(3)[labels]
    a = CrossEntropyLoss().forward(logits, labels)
    b = CrossEntropyLoss().forward(logits, onehot)
    assert np.isclose(a, b)
    # manual reference
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    assert np.isclose(a, -np.mean(np.log(p[[0, 1], labels])))


def test_cross_entropy_gradient_matches_numerical():
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(4, 3))
    labels = np.array([0, 1, 2, 1])
    loss = CrossEntropyLoss()

    def f():
        return loss.forward(logits, labels)

    loss.forward(logits, labels)
    assert np.allclose(loss.backward(), numerical_gradient(f, logits), atol=1e-6)


def test_cross_entropy_invalid_inputs_raise():
    loss = CrossEntropyLoss()
    with pytest.raises(ValueError):
        loss.forward(np.ones(3), np.array([0, 1, 2]))  # logits not 2D
    with pytest.raises(ValueError):
        loss.forward(np.ones((2, 3)), np.array([0, 5]))  # label out of range
    with pytest.raises(ValueError):
        loss.forward(np.ones((2, 3)), np.array([0, 1, 2]))  # wrong label length


def test_mse_and_bce_shape_mismatch_raise():
    with pytest.raises(ValueError):
        MSELoss().forward(np.ones((2, 1)), np.ones((3, 1)))
    with pytest.raises(ValueError):
        BCELoss().forward(np.ones((2, 1)), np.ones((2, 2)))
