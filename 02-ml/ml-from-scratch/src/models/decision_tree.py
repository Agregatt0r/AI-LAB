"""CART-style decision trees (NumPy only).

DecisionTreeClassifierScratch: binary labels (0/1), Gini impurity.
DecisionTreeRegressorScratch: continuous targets, variance (SSE) reduction.
"""

import numpy as np


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, value):
        self.value = value
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None

    @property
    def is_leaf(self):
        return self.left is None


class _BaseDecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.root_ = None
        self.n_features_ = None
        self._rng = None

    # Subclasses define the impurity measure.
    def _node_cost(self, y):
        """Total impurity of a node: n * impurity(y)."""
        raise NotImplementedError

    def _split_costs(self, y_sorted):
        """Total impurity of the two children for every split position (length n-1)."""
        raise NotImplementedError

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.n_features_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self.root_ = self._build(X, y, depth=0)
        return self

    def _candidate_features(self):
        if self.max_features is None or self.max_features >= self.n_features_:
            return range(self.n_features_)
        return self._rng.choice(self.n_features_, size=self.max_features, replace=False)

    def _build(self, X, y, depth):
        node = _Node(value=float(np.mean(y)))

        n = len(y)
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or n < self.min_samples_split
            or np.all(y == y[0])
        ):
            return node

        parent_cost = self._node_cost(y)
        best = None  # (gain, feature, threshold)

        for f in self._candidate_features():
            x = X[:, f]
            order = np.argsort(x, kind="stable")
            xs = x[order]
            ys = y[order]

            # Only split between distinct values
            valid = xs[1:] > xs[:-1]
            if not valid.any():
                continue

            gains = np.where(valid, parent_cost - self._split_costs(ys), -np.inf)
            i = int(np.argmax(gains))
            if gains[i] > 1e-12 and (best is None or gains[i] > best[0]):
                best = (gains[i], f, (xs[i] + xs[i + 1]) / 2)

        if best is None:
            return node

        _, feature, threshold = best
        mask = X[:, feature] <= threshold
        if not (0 < mask.sum() < n):
            return node

        node.feature = feature
        node.threshold = threshold
        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _predict_value(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X))
        self._fill(self.root_, X, np.arange(len(X)), out)
        return out

    def _fill(self, node, X, idx, out):
        if idx.size == 0:
            return
        if node.is_leaf:
            out[idx] = node.value
            return
        mask = X[idx, node.feature] <= node.threshold
        self._fill(node.left, X, idx[mask], out)
        self._fill(node.right, X, idx[~mask], out)


class DecisionTreeClassifierScratch(_BaseDecisionTree):
    """Binary classification tree with Gini impurity."""

    def _node_cost(self, y):
        n = len(y)
        p = np.mean(y)
        return n * 2 * p * (1 - p)

    def _split_costs(self, y_sorted):
        n = len(y_sorted)
        n_left = np.arange(1, n)
        n_right = n - n_left

        positives_left = np.cumsum(y_sorted)[:-1]
        p_left = positives_left / n_left
        p_right = (y_sorted.sum() - positives_left) / n_right

        return n_left * 2 * p_left * (1 - p_left) + n_right * 2 * p_right * (1 - p_right)

    def predict_proba(self, X):
        return self._predict_value(X)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class DecisionTreeRegressorScratch(_BaseDecisionTree):
    """Regression tree minimizing the sum of squared errors."""

    def _node_cost(self, y):
        return float(np.sum((y - np.mean(y)) ** 2))

    def _split_costs(self, y_sorted):
        n = len(y_sorted)
        n_left = np.arange(1, n)
        n_right = n - n_left

        csum = np.cumsum(y_sorted)
        csq = np.cumsum(y_sorted ** 2)

        sum_left = csum[:-1]
        sq_left = csq[:-1]
        sum_right = csum[-1] - sum_left
        sq_right = csq[-1] - sq_left

        sse_left = sq_left - sum_left ** 2 / n_left
        sse_right = sq_right - sum_right ** 2 / n_right
        return sse_left + sse_right

    def predict(self, X):
        return self._predict_value(X)
