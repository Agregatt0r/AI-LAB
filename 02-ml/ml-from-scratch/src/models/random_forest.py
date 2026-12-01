"""Random forest classifier built from scratch (bagging + random feature subsets)."""

import numpy as np

from .decision_tree import DecisionTreeClassifierScratch


class RandomForestClassifierScratch:
    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        max_features="sqrt",
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.trees_ = []

    def _resolve_max_features(self, n_features):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features is None:
            return n_features
        return int(self.max_features)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape

        max_features = self._resolve_max_features(n_features)
        rng = np.random.default_rng(self.random_state)

        self.trees_ = []
        for _ in range(self.n_estimators):
            # Bootstrap sample (with replacement)
            idx = rng.integers(0, n_samples, size=n_samples)

            tree = DecisionTreeClassifierScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)

        return self

    def predict_proba(self, X):
        return np.mean([tree.predict_proba(X) for tree in self.trees_], axis=0)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
