"""K-Means clustering with k-means++ initialization (NumPy only)."""

import numpy as np


def _squared_distances(X, centers):
    d2 = (
        np.sum(X ** 2, axis=1)[:, None]
        - 2 * X @ centers.T
        + np.sum(centers ** 2, axis=1)[None, :]
    )
    return np.maximum(d2, 0.0)


class KMeansScratch:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-6, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0

    def _init_centers(self, X, rng):
        n = len(X)
        centers = [X[rng.integers(n)]]
        for _ in range(1, self.n_clusters):
            d2 = np.min(_squared_distances(X, np.array(centers)), axis=1)
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1 / n)
            centers.append(X[rng.choice(n, p=probs)])
        return np.array(centers)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)

        centers = self._init_centers(X, rng)

        for it in range(self.max_iter):
            labels = np.argmin(_squared_distances(X, centers), axis=1)

            new_centers = centers.copy()
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    new_centers[k] = members.mean(axis=0)

            shift = np.sum((new_centers - centers) ** 2)
            centers = new_centers
            self.n_iter_ = it + 1
            if shift <= self.tol:
                break

        d2 = _squared_distances(X, centers)
        self.cluster_centers_ = centers
        self.labels_ = np.argmin(d2, axis=1)
        self.inertia_ = float(np.sum(np.min(d2, axis=1)))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.argmin(_squared_distances(X, self.cluster_centers_), axis=1)
