"""DBSCAN density-based clustering (NumPy only).

Label -1 marks noise points.
"""

import numpy as np


class DBSCANScratch:
    def __init__(self, eps=0.5, min_samples=5, batch_size=1024):
        self.eps = eps
        self.min_samples = min_samples
        self.batch_size = batch_size
        self.labels_ = None
        self.core_sample_indices_ = None
        self.n_clusters_ = 0

    def _neighborhoods(self, X):
        """Indices of all points within eps of each point (the point itself included)."""
        sq_norms = np.sum(X ** 2, axis=1)
        eps2 = self.eps ** 2
        neighbors = []
        for start in range(0, len(X), self.batch_size):
            end = min(start + self.batch_size, len(X))
            d2 = sq_norms[start:end, None] - 2 * X[start:end] @ X.T + sq_norms[None, :]
            within = d2 <= eps2
            neighbors.extend(np.flatnonzero(row) for row in within)
        return neighbors

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n = len(X)

        neighbors = self._neighborhoods(X)
        is_core = np.array([len(nb) >= self.min_samples for nb in neighbors])

        labels = np.full(n, -1)
        cluster_id = 0

        for i in range(n):
            if labels[i] != -1 or not is_core[i]:
                continue

            # Grow a new cluster from core point i (density-reachable expansion)
            labels[i] = cluster_id
            stack = [i]
            while stack:
                p = stack.pop()
                for q in neighbors[p]:
                    if labels[q] == -1:
                        labels[q] = cluster_id
                        if is_core[q]:
                            stack.append(q)
            cluster_id += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.n_clusters_ = cluster_id
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
