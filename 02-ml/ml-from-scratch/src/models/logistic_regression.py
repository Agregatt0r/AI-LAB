"""Binary logistic regression trained with batch gradient descent (NumPy only)."""

import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.1, epochs=2000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def _log_loss(self, X, y, eps=1e-15):
        p = np.clip(sigmoid(X @ self.weights + self.bias), eps, 1 - eps)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for epoch in range(self.epochs):
            # 1. Forward pass: predicted probabilities
            y_prob = sigmoid(X @ self.weights + self.bias)

            # 2. Errors (gradient of binary cross-entropy w.r.t. the logit)
            errors = y_prob - y

            # 3. Gradients
            dw = (1 / n_samples) * (X.T @ errors)
            db = np.mean(errors)

            # 4. Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # 5. Track loss
            if epoch % 100 == 0:
                self.loss_history.append(self._log_loss(X, y))

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return sigmoid(X @ self.weights + self.bias)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
