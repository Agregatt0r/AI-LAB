"""Principal Component Analysis via eigendecomposition of the covariance matrix."""

import numpy as np


class PCAScratch:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape

        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_

        cov = (X_centered.T @ X_centered) / (n_samples - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # eigh returns ascending order; sort by variance explained (descending)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.clip(eigenvalues[order], 0.0, None)
        eigenvectors = eigenvectors[:, order]

        # Deterministic sign: largest-magnitude entry of each component is positive
        max_idx = np.argmax(np.abs(eigenvectors), axis=0)
        signs = np.sign(eigenvectors[max_idx, np.arange(n_features)])
        signs[signs == 0] = 1.0
        eigenvectors = eigenvectors * signs

        k = n_features if self.n_components is None else self.n_components
        self.components_ = eigenvectors[:, :k].T
        self.explained_variance_ = eigenvalues[:k]
        self.explained_variance_ratio_ = eigenvalues[:k] / eigenvalues.sum()
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        Z = np.asarray(Z, dtype=float)
        return Z @ self.components_ + self.mean_
