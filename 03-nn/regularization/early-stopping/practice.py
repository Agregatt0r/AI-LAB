# Practice: Early stopping on a deliberately overfitting network.
# Trains a model with many hidden units on a small noisy dataset and stops
# at the best validation loss, restoring the best parameters.

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def bce(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class TinyMLP:
    """One hidden tanh layer, sigmoid output, manual gradients."""

    def __init__(self, d_in, hidden, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.5, size=(d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.5, size=(hidden, 1))
        self.b2 = np.zeros(1)

    def forward(self, X):
        self.A1 = np.tanh(X @ self.W1 + self.b1)
        return sigmoid(self.A1 @ self.W2 + self.b2)

    def step(self, X, y, lr):
        P = self.forward(X)
        n = X.shape[0]
        dZ2 = (P - y) / n
        dZ1 = (dZ2 @ self.W2.T) * (1 - self.A1 ** 2)
        self.W2 -= lr * (self.A1.T @ dZ2)
        self.b2 -= lr * dZ2.sum(axis=0)
        self.W1 -= lr * (X.T @ dZ1)
        self.b1 -= lr * dZ1.sum(axis=0)

    def state(self):
        return [p.copy() for p in (self.W1, self.b1, self.W2, self.b2)]

    def load(self, state):
        self.W1, self.b1, self.W2, self.b2 = [s.copy() for s in state]


def train_with_early_stopping(model, Xtr, ytr, Xva, yva, lr=0.5, max_epochs=3000, patience=100):
    best_val, best_state, best_epoch, wait = np.inf, None, 0, 0
    history = []
    for epoch in range(max_epochs):
        model.step(Xtr, ytr, lr)
        tr = bce(ytr, model.forward(Xtr))
        va = bce(yva, model.forward(Xva))
        history.append((tr, va))
        if va < best_val - 1e-6:
            best_val, best_state, best_epoch, wait = va, model.state(), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load(best_state)
    return history, best_epoch, best_val


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # Small noisy training set, many hidden units -> overfitting
    def make(n):
        X = rng.normal(size=(n, 2))
        y = ((X[:, 0] * X[:, 1] + rng.normal(0, 0.5, n)) > 0).astype(float).reshape(-1, 1)
        return X, y

    Xtr, ytr = make(30)
    Xva, yva = make(300)

    model = TinyMLP(d_in=2, hidden=64, seed=1)
    history, best_epoch, best_val = train_with_early_stopping(model, Xtr, ytr, Xva, yva)

    final_tr, final_va = history[-1]
    print(f"Stopped after {len(history)} epochs; best epoch = {best_epoch}")
    print(f"Final train loss: {final_tr:.4f}, final val loss: {final_va:.4f}")
    print(f"Restored best val loss: {best_val:.4f}")

    # Overfitting signal: training loss went below validation loss
    assert final_tr < final_va
    # The restored model is the best one seen during training
    assert np.isclose(bce(yva, model.forward(Xva)), best_val)
    print("Early stopping restored the best validation checkpoint.")
