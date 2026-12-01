"""Evaluation metrics implemented with NumPy."""

import numpy as np


def mean_absolute_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot)


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def precision_recall_f1(y_true, y_pred, positive=1):
    """Binary precision, recall and F1 for the given positive label."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp = np.sum((y_pred == positive) & (y_true == positive))
    fp = np.sum((y_pred == positive) & (y_true != positive))
    fn = np.sum((y_pred != positive) & (y_true == positive))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return float(precision), float(recall), float(f1)


def silhouette_score(X, labels, batch_size=1024):
    """Mean silhouette coefficient. Each label is treated as a separate cluster."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)

    unique = np.unique(labels)
    if unique.size < 2:
        raise ValueError("Silhouette score needs at least 2 clusters.")

    onehot = (labels[:, None] == unique[None, :]).astype(float)
    sizes = onehot.sum(axis=0)
    own_all = np.searchsorted(unique, labels)
    sq_norms = np.sum(X ** 2, axis=1)

    scores = np.empty(len(X))
    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))
        rows = np.arange(end - start)

        d2 = sq_norms[start:end, None] - 2 * X[start:end] @ X.T + sq_norms[None, :]
        dist = np.sqrt(np.maximum(d2, 0.0))

        sums = dist @ onehot  # (batch, n_clusters): summed distance to each cluster
        own = own_all[start:end]
        own_size = sizes[own]

        a = np.where(own_size > 1, sums[rows, own] / np.maximum(own_size - 1, 1), 0.0)

        means = sums / sizes
        means[rows, own] = np.inf
        b = means.min(axis=1)

        denom = np.maximum(a, b)
        s = np.where(denom > 0, (b - a) / np.where(denom > 0, denom, 1.0), 0.0)
        scores[start:end] = np.where(own_size > 1, s, 0.0)

    return float(scores.mean())
