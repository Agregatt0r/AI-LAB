import numpy as np
import pytest

from nn.activations import ReLU, Sigmoid, Softmax, Tanh
from nn.utils import numerical_gradient


def _check_elementwise_backward(act, x):
    """For f(x).sum() as loss, backward(ones) must equal the numerical derivative."""
    act.forward(x)
    analytic = act.backward(np.ones_like(x))

    def loss():
        return float(np.sum(act.forward(x)))

    numeric = numerical_gradient(loss, x)
    assert np.allclose(analytic, numeric, atol=1e-6)


def test_relu_forward_and_known_values():
    x = np.array([-2.0, -0.5, 0.0, 1.5])
    assert np.array_equal(ReLU().forward(x), [0.0, 0.0, 0.0, 1.5])


def test_relu_backward_matches_numerical():
    x = np.array([[-1.0, 0.5, 2.0], [0.3, -0.7, 1.2]])
    _check_elementwise_backward(ReLU(), x.copy())


def test_sigmoid_known_value_and_backward():
    act = Sigmoid()
    assert np.isclose(act.forward(np.array([0.0]))[0], 0.5)
    x = np.array([[-3.0, -0.1, 0.4, 2.5]])
    _check_elementwise_backward(Sigmoid(), x.copy())


def test_tanh_known_value_and_backward():
    assert np.isclose(Tanh().forward(np.array([1.0]))[0], np.tanh(1.0))
    x = np.array([[-2.0, -0.3, 0.8, 1.7]])
    _check_elementwise_backward(Tanh(), x.copy())


def test_softmax_rows_sum_to_one_and_stable():
    z = np.array([[1000.0, 1001.0, 1002.0], [0.0, 0.0, 0.0]])
    p = Softmax().forward(z)
    assert np.all(np.isfinite(p))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[1], 1 / 3)


def test_softmax_backward_matches_numerical_for_random_upstream():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 5))
    g = rng.normal(size=(4, 5))  # arbitrary upstream gradient
    act = Softmax()
    act.forward(x)
    analytic = act.backward(g)

    def loss():
        return float(np.sum(act.forward(x) * g))

    numeric = numerical_gradient(loss, x)
    assert np.allclose(analytic, numeric, atol=1e-6)


def test_backward_before_forward_raises():
    for act in (ReLU(), Sigmoid(), Tanh(), Softmax()):
        with pytest.raises(RuntimeError):
            act.backward(np.ones((1, 1)))
