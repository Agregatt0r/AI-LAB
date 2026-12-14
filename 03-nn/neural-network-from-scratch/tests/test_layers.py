import numpy as np
import pytest

from nn.initializers import get_initializer, he_normal, xavier_uniform
from nn.layers import Linear
from nn.utils import numerical_gradient


def test_forward_shape_and_known_values():
    layer = Linear(2, 2, init="he", seed=0)
    layer.W = np.array([[0.5, 1.0], [-1.0, 0.0]])
    layer.b = np.array([0.5, -0.5])
    out = layer.forward(np.array([[1.0, 2.0]]))
    assert out.shape == (1, 2)
    assert np.allclose(out, [[-1.0, 0.5]])


def test_backward_matches_manual_formulas():
    layer = Linear(2, 2, seed=0)
    layer.W = np.array([[0.5, 1.0], [-1.0, 0.0]])
    layer.b = np.array([0.5, -0.5])
    layer.forward(np.array([[1.0, 2.0]]))
    dX = layer.backward(np.array([[1.0, 2.0]]))
    assert np.allclose(layer.dW, [[1.0, 2.0], [2.0, 4.0]])
    assert np.allclose(layer.db, [1.0, 2.0])
    assert np.allclose(dX, [[2.5, -1.0]])


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    layer = Linear(4, 3, seed=1)
    X = rng.normal(size=(6, 4))
    G = rng.normal(size=(6, 3))  # arbitrary upstream gradient, loss = sum(Z * G)

    layer.forward(X)
    dX = layer.backward(G)

    def loss():
        return float(np.sum(layer.forward(X) * G))

    assert np.allclose(layer.dW, numerical_gradient(loss, layer.W), atol=1e-6)
    assert np.allclose(layer.db, numerical_gradient(loss, layer.b), atol=1e-6)
    assert np.allclose(dX, numerical_gradient(loss, X), atol=1e-6)


def test_invalid_shapes_raise():
    layer = Linear(3, 2, seed=0)
    with pytest.raises(ValueError):
        layer.forward(np.ones(3))  # not 2D
    with pytest.raises(ValueError):
        layer.forward(np.ones((4, 5)))  # wrong feature count
    layer.forward(np.ones((4, 3)))
    with pytest.raises(ValueError):
        layer.backward(np.ones((4, 5)))  # wrong upstream shape


def test_backward_before_forward_raises():
    with pytest.raises(RuntimeError):
        Linear(2, 2).backward(np.ones((1, 2)))


def test_invalid_sizes_raise():
    with pytest.raises(ValueError):
        Linear(0, 3)


def test_initializer_scales_and_lookup():
    rng = np.random.default_rng(0)
    W = he_normal(400, 300, rng)
    assert abs(W.std() - np.sqrt(2 / 400)) < 0.005
    Wx = xavier_uniform(100, 100, rng)
    assert np.abs(Wx).max() <= np.sqrt(6 / 200) + 1e-12
    assert get_initializer("xavier") is xavier_uniform
    with pytest.raises(ValueError):
        get_initializer("unknown")
