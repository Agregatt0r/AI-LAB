import numpy as np
import pytest
from sklearn.metrics import confusion_matrix as sk_cm
from sklearn.metrics import f1_score

from nn.metrics import accuracy, confusion_matrix, macro_f1, per_class_precision_recall_f1


def test_accuracy_matches_manual():
    assert accuracy(np.array([0, 1, 2, 2]), np.array([0, 1, 1, 2])) == 0.75


def test_confusion_matrix_matches_sklearn():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 4, size=200)
    y_pred = rng.integers(0, 4, size=200)
    assert np.array_equal(confusion_matrix(y_true, y_pred, 4), sk_cm(y_true, y_pred, labels=range(4)))


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 5, size=300)
    y_pred = np.where(rng.random(300) < 0.7, y_true, rng.integers(0, 5, size=300))
    assert np.isclose(macro_f1(y_true, y_pred, 5), f1_score(y_true, y_pred, average="macro"))


def test_precision_recall_handles_missing_class():
    # class 2 is never predicted and never occurs in the first row
    cm = np.array([[3, 0, 0], [0, 2, 0], [1, 0, 0]])
    m = per_class_precision_recall_f1(cm)
    assert m["precision"][2] == 0.0 and m["recall"][2] == 0.0 and m["f1"][2] == 0.0


def test_metric_inputs_validated():
    with pytest.raises(ValueError):
        accuracy(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        confusion_matrix(np.array([0, 5]), np.array([0, 1]), 3)
