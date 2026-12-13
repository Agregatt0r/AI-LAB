# Practice: Full backpropagation for a network with one hidden layer, trained on XOR.
# No autograd / PyTorch: all gradients are computed by hand.
#   Z1 = X W1 + b1,  A1 = tanh(Z1)
#   Z2 = A1 W2 + b2, P  = sigmoid(Z2)
#   L  = BCE(P, y)

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def bce(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class OneHiddenLayerNet:
    def __init__(self, d_in, hidden, d_out=1, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / d_in), size=(d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, d_out))
        self.b2 = np.zeros(d_out)

    def forward(self, X):
        self.X = X
        self.A1 = np.tanh(X @ self.W1 + self.b1)
        self.P = sigmoid(self.A1 @ self.W2 + self.b2)
        return self.P

    def backward(self, y):
        """Gradients of mean BCE. Expects forward() to have been called on the same batch."""
        N = self.X.shape[0]
        dZ2 = (self.P - y) / N                       # dL/dZ2
        dW2 = self.A1.T @ dZ2                        # dL/dW2
        db2 = dZ2.sum(axis=0)                        # dL/db2
        dA1 = dZ2 @ self.W2.T                        # dL/dA1
        dZ1 = dA1 * (1.0 - self.A1 ** 2)             # dL/dZ1 (tanh')
        dW1 = self.X.T @ dZ1                         # dL/dW1
        db1 = dZ1.sum(axis=0)                        # dL/db1
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def step(self, grads, lr):
        self.W1 -= lr * grads["W1"]
        self.b1 -= lr * grads["b1"]
        self.W2 -= lr * grads["W2"]
        self.b2 -= lr * grads["b2"]


if __name__ == "__main__":
    X = np.array([[0.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 0.0],
                  [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])

    net = OneHiddenLayerNet(d_in=2, hidden=4, seed=0)
    lr, epochs = 1.0, 5000
    losses = []
    for epoch in range(epochs):
        P = net.forward(X)
        losses.append(bce(y, P))
        grads = net.backward(y)
        net.step(grads, lr)

    print(f"Initial loss: {losses[0]:.4f}")
    print(f"Final loss:   {losses[-1]:.6f}")
    P = net.forward(X)
    preds = (P >= 0.5).astype(int)
    for xi, yi, pi in zip(X, y.ravel(), P.ravel()):
        print(f"x = {xi.astype(int)} | target = {int(yi)} | p = {pi:.4f}")
    accuracy = np.mean(preds == y)
    print(f"Accuracy: {accuracy:.2f}")
    assert losses[-1] < losses[0]
    assert accuracy == 1.0
    print("XOR learned by a network with one hidden layer, trained with hand-written backprop.")
