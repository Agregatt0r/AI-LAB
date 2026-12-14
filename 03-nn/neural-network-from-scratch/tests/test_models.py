import os

import numpy as np
import pytest

from nn.activations import ReLU, Sigmoid, Softmax
from nn.layers import Linear
from nn.losses import BCELoss, CrossEntropyLoss, MSELoss
from nn.models import Sequential
from nn.optimizers import SGD, Adam


def _xor_data():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])
    return X, y


def test_sequential_requires_layers():
    with pytest.raises(ValueError):
        Sequential()


def test_predict_shapes_and_classes():
    model = Sequential(Linear(2, 3, seed=0), ReLU(), Linear(3, 1, seed=1), Sigmoid())
    X, _ = _xor_data()
    assert model.predict(X).shape == (4, 1)
    assert model.predict_classes(X).shape == (4,)
    multi = Sequential(Linear(2, 3, seed=0), Softmax())
    assert multi.predict_classes(X).shape == (4,)


def test_fit_learns_xor_with_adam():
    X, y = _xor_data()
    model = Sequential(Linear(2, 8, init="xavier", seed=0), Sigmoid(), Linear(8, 1, init="xavier", seed=1), Sigmoid())
    history = model.fit(X, y, BCELoss(), Adam(lr=0.05), epochs=2000, batch_size=None, seed=0)
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert history["train_loss"][-1] < 0.05
    assert np.array_equal(model.predict_classes(X), y.ravel().astype(int))


def test_fit_records_validation_loss():
    X, y = _xor_data()
    model = Sequential(Linear(2, 4, seed=0), Sigmoid(), Linear(4, 1, seed=1), Sigmoid())
    history = model.fit(X, y, BCELoss(), SGD(lr=0.5), epochs=5, X_val=X, y_val=y, seed=0)
    assert len(history["train_loss"]) == 5
    assert len(history["val_loss"]) == 5


def test_minibatch_training_runs_and_reduces_loss():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = (X[:, 0] - X[:, 1] > 0).astype(float).reshape(-1, 1)
    model = Sequential(Linear(3, 4, seed=0), Sigmoid(), Linear(4, 1, seed=1), Sigmoid())
    history = model.fit(X, y, BCELoss(), Adam(lr=0.01), epochs=30, batch_size=16, seed=0)
    assert history["train_loss"][-1] < history["train_loss"][0]


def test_evaluate_returns_loss_and_metric():
    X, y = _xor_data()
    model = Sequential(Linear(2, 1, seed=0), Sigmoid())
    result = model.evaluate(X, y, BCELoss(), metric=lambda yt, yp: np.mean(yt.ravel() == yp))
    assert set(result) == {"loss", "metric"}
    assert 0.0 <= result["metric"] <= 1.0


def test_multiclass_fit_with_cross_entropy():
    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    labels = rng.integers(0, 3, size=150)
    X = centers[labels] + rng.normal(0, 0.3, size=(150, 2))
    model = Sequential(Linear(2, 8, seed=0), ReLU(), Linear(8, 3, seed=1))
    model.fit(X, labels, CrossEntropyLoss(), Adam(lr=0.05), epochs=100, batch_size=32, seed=0)
    acc = np.mean(model.predict_classes(X) == labels)
    assert acc > 0.95


def test_fit_validates_inputs():
    X, y = _xor_data()
    model = Sequential(Linear(2, 1, seed=0), Sigmoid())
    with pytest.raises(ValueError):
        model.fit(X, y[:2], BCELoss(), SGD(), epochs=1)
    with pytest.raises(ValueError):
        model.fit(X, y, BCELoss(), SGD(), epochs=0)
    with pytest.raises(ValueError):
        model.fit(X, y, BCELoss(), SGD(), epochs=1, batch_size=0)


def test_save_and_load_round_trip(tmp_path):
    X, _ = _xor_data()
    model = Sequential(Linear(2, 4, seed=0), ReLU(), Linear(4, 1, seed=1), Sigmoid())
    path = os.path.join(tmp_path, "model.npz")
    model.save(path)

    fresh = Sequential(Linear(2, 4, seed=99), ReLU(), Linear(4, 1, seed=98), Sigmoid())
    assert not np.allclose(fresh.predict(X), model.predict(X))
    fresh.load(path)
    assert np.allclose(fresh.predict(X), model.predict(X))


def test_load_rejects_mismatched_architecture(tmp_path):
    model = Sequential(Linear(2, 4, seed=0), Sigmoid(), Linear(4, 1, seed=1))
    path = os.path.join(tmp_path, "model.npz")
    model.save(path)
    other = Sequential(Linear(2, 5, seed=0), Sigmoid(), Linear(5, 1, seed=1))
    with pytest.raises(ValueError):
        other.load(path)


def test_forward_rejects_wrong_input_width():
    model = Sequential(Linear(2, 4, seed=0), Sigmoid())
    with pytest.raises(ValueError):
        model.forward(np.ones((3, 5)))
