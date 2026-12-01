"""Linear regression trained with batch gradient descent (NumPy only)."""

import numpy as np


class LinearRegressionScratch:
    def __init__(self, learning_rate=0.01, epochs=2000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n_samples, n_features = X.shape

        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for epoch in range(self.epochs):
            # 1. Forward pass: make predictions
            y_pred = X @ self.weights + self.bias

            # 2. Calculate errors
            errors = y_pred - y

            # 3. Calculate gradients
            dw = (2 / n_samples) * (X.T @ errors)
            db = (2 / n_samples) * np.sum(errors)

            # 4. Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # 5. Track loss
            if epoch % 100 == 0:
                predictions = X @ self.weights + self.bias
                mse = np.mean((predictions - y) ** 2)
                self.loss_history.append(mse)

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.weights + self.bias
