"""Gradient boosting classifier built from scratch (log-loss, regression trees).

Simplification: each tree's leaves store the mean residual (first-order step),
not the Newton step used by production libraries.
"""

import numpy as np

from .decision_tree import DecisionTreeRegressorScratch
from .logistic_regression import sigmoid


class GradientBoostingClassifierScratch:
    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        min_samples_split=2,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.init_score_ = 0.0
        self.trees_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        # Initial prediction: log-odds of the class prior
        p0 = np.clip(np.mean(y), 1e-15, 1 - 1e-15)
        self.init_score_ = np.log(p0 / (1 - p0))

        F = np.full(len(y), self.init_score_)
        self.trees_ = []

        for _ in range(self.n_estimators):
            # Negative gradient of log-loss w.r.t. the raw score F
            residuals = y - sigmoid(F)

            tree = DecisionTreeRegressorScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
            )
            tree.fit(X, residuals)

            F += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.init_score_)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        return F

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
