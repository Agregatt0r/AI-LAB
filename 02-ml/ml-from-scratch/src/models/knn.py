"""K-Nearest Neighbors classifier for binary labels (NumPy only)."""

import numpy as np


class KNNClassifierScratch:
    def __init__(self, n_neighbors=5, batch_size=512):
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        # KNN is a lazy learner: fitting only stores the training data.
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)
        return self

    def predict_proba(self, X):
        """Share of class-1 neighbours among the k nearest training points."""
        X = np.asarray(X, dtype=float)
        k = self.n_neighbors
        train_sq = np.sum(self.X_train ** 2, axis=1)

        proba = np.empty(len(X))
        for start in range(0, len(X), self.batch_size):
            end = min(start + self.batch_size, len(X))
            batch = X[start:end]

            # Squared Euclidean distances: |a|^2 - 2a.b + |b|^2
            d2 = (
                np.sum(batch ** 2, axis=1)[:, None]
                - 2 * batch @ self.X_train.T
                + train_sq[None, :]
            )
            nearest = np.argpartition(d2, k - 1, axis=1)[:, :k]
            proba[start:end] = self.y_train[nearest].mean(axis=1)

        return proba

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
