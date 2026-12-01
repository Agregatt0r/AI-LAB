import numpy as np
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    silhouette_score,
)

from src import metrics


def test_regression_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=100)
    y_pred = y_true + rng.normal(scale=0.5, size=100)

    assert np.isclose(metrics.mean_absolute_error(y_true, y_pred), mean_absolute_error(y_true, y_pred))
    assert np.isclose(metrics.mean_squared_error(y_true, y_pred), mean_squared_error(y_true, y_pred))
    assert np.isclose(metrics.root_mean_squared_error(y_true, y_pred), np.sqrt(mean_squared_error(y_true, y_pred)))
    assert np.isclose(metrics.r2_score(y_true, y_pred), r2_score(y_true, y_pred))


def test_accuracy_and_binary_prf_match_sklearn():
    y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 0, 1, 1, 0, 1, 1])

    assert np.isclose(metrics.accuracy_score(y_true, y_pred), accuracy_score(y_true, y_pred))

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1)
    mp, mr, mf = metrics.precision_recall_f1(y_true, y_pred, positive=1)
    assert np.isclose(mp, p)
    assert np.isclose(mr, r)
    assert np.isclose(mf, f1)


def test_silhouette_matches_sklearn():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 1, (50, 2)), rng.normal(5, 1, (50, 2)), rng.normal((0, 6), 1, (50, 2))])
    labels = np.repeat([0, 1, 2], 50)

    assert np.isclose(metrics.silhouette_score(X, labels), silhouette_score(X, labels))


def test_silhouette_requires_two_clusters():
    X = np.zeros((5, 2))
    try:
        metrics.silhouette_score(X, np.zeros(5, dtype=int))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
