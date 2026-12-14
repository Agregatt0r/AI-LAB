"""End-to-end gradient checks: backprop through a full Sequential vs finite differences."""

import numpy as np
import pytest

from nn.activations import ReLU, Sigmoid, Softmax, Tanh
from nn.layers import Linear
from nn.losses import BCELoss, CrossEntropyLoss, MSELoss
from nn.models import Sequential
from nn.utils import numerical_gradient, relative_error


def _sequential_grad_check(model, loss_fn, X, y, atol=1e-6):
    """Compare every parameter gradient produced by backward() with finite differences."""
    def f():
        return loss_fn.forward(model.forward(X), y)

    f()
    model.backward(loss_fn.backward())
    analytic = model.gradients()
    params = model.parameters()
    assert len(analytic) == len(params)
    for p, g in zip(params, analytic):
        num = numerical_gradient(f, p)
        assert relative_error(g, num) < 1e-6 or np.allclose(g, num, atol=atol)


def test_two_layer_tanh_mse_gradients():
    rng = np.random.default_rng(0)
    model = Sequential(Linear(3, 5, init="xavier", seed=0), Tanh(), Linear(5, 2, init="xavier", seed=1))
    _sequential_grad_check(model, MSELoss(), rng.normal(size=(7, 3)), rng.normal(size=(7, 2)))


def test_relu_sigmoid_bce_gradients():
    rng = np.random.default_rng(1)
    model = Sequential(Linear(4, 6, init="he", seed=2), ReLU(), Linear(6, 1, seed=3), Sigmoid())
    X = rng.normal(size=(8, 4))
    y = rng.integers(0, 2, size=(8, 1)).astype(float)
    _sequential_grad_check(model, BCELoss(), X, y)


def test_linear_softmax_cross_entropy_gradients():
    rng = np.random.default_rng(2)
    model = Sequential(Linear(5, 4, seed=4), Tanh(), Linear(4, 3, seed=5))
    X = rng.normal(size=(6, 5))
    y = rng.integers(0, 3, size=6)
    _sequential_grad_check(model, CrossEntropyLoss(), X, y)


def test_explicit_softmax_head_gradients_with_mse():
    # Softmax as a layer (not fused into the loss): check it inside a network too.
    rng = np.random.default_rng(3)
    model = Sequential(Linear(3, 4, seed=6), ReLU(), Linear(4, 3, seed=7), Softmax())
    X = rng.normal(size=(5, 3))
    y = np.eye(3)[rng.integers(0, 3, size=5)]
    _sequential_grad_check(model, MSELoss(), X, y)


def test_deep_network_gradients():
    rng = np.random.default_rng(4)
    model = Sequential(
        Linear(2, 4, seed=8), Tanh(),
        Linear(4, 4, seed=9), Sigmoid(),
        Linear(4, 3, seed=10), ReLU(),
        Linear(3, 1, seed=11), Sigmoid(),
    )
    X = rng.normal(size=(10, 2))
    y = rng.integers(0, 2, size=(10, 1)).astype(float)
    _sequential_grad_check(model, BCELoss(), X, y)


def test_gradient_check_detects_a_broken_backward():
    # A deliberately wrong gradient must be caught by the same check.
    rng = np.random.default_rng(5)
    model = Sequential(Linear(3, 3, seed=12), Tanh(), Linear(3, 1, seed=13))
    X = rng.normal(size=(6, 3))
    y = rng.normal(size=(6, 1))
    loss_fn = MSELoss()

    def f():
        return loss_fn.forward(model.forward(X), y)

    f()
    model.backward(loss_fn.backward())
    first = model.layers[0]
    first.dW = first.dW * 1.5  # inject a bug
    num = numerical_gradient(f, first.W)
    assert relative_error(first.dW, num) > 1e-3


@pytest.mark.parametrize("act", [ReLU, Sigmoid, Tanh])
def test_activation_inside_network_is_differentiable(act):
    rng = np.random.default_rng(6)
    model = Sequential(Linear(2, 3, seed=14), act(), Linear(3, 1, seed=15))
    X = rng.normal(size=(4, 2))
    y = rng.normal(size=(4, 1))
    _sequential_grad_check(model, MSELoss(), X, y)
