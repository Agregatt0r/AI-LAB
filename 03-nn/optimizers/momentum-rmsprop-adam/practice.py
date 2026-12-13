# Practice: SGD, SGD + Momentum, and Adam implemented from scratch.
# Compared on the same problem: minimize the ill-conditioned quadratic
#   L(w) = 0.5 * (a * w1^2 + c * w2^2)   with a = 1, c = 25  (narrow valley)

import numpy as np


class SGD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, params, grads):
        return params - self.lr * grads


class Momentum:
    def __init__(self, lr, beta=0.9):
        self.lr, self.beta = lr, beta
        self.v = None

    def step(self, params, grads):
        if self.v is None:
            self.v = np.zeros_like(params)
        self.v = self.beta * self.v + grads
        return params - self.lr * self.v


class RMSProp:
    def __init__(self, lr, rho=0.9, eps=1e-8):
        self.lr, self.rho, self.eps = lr, rho, eps
        self.s = None

    def step(self, params, grads):
        if self.s is None:
            self.s = np.zeros_like(params)
        self.s = self.rho * self.s + (1 - self.rho) * grads ** 2
        return params - self.lr * grads / (np.sqrt(self.s) + self.eps)


class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1 - self.beta2) * grads ** 2
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def loss_and_grad(w, a=1.0, c=25.0):
    loss = 0.5 * (a * w[0] ** 2 + c * w[1] ** 2)
    grad = np.array([a * w[0], c * w[1]])
    return loss, grad


def run(optimizer, steps=200, start=(5.0, 1.0)):
    w = np.array(start, dtype=float)
    for _ in range(steps):
        _, g = loss_and_grad(w)
        w = optimizer.step(w, g)
    return loss_and_grad(w)[0]


if __name__ == "__main__":
    # 1. Adam bias correction on the very first step (should equal lr * sign(g) approx)
    adam = Adam(lr=0.1)
    w0 = np.array([1.0])
    w1 = adam.step(w0, np.array([2.0]))
    print(f"Adam first step: {w0[0]:.4f} -> {w1[0]:.4f} (step = {w0[0] - w1[0]:.4f} ~ lr)")
    assert np.isclose(w0[0] - w1[0], 0.1, atol=1e-3)

    # 2. Compare optimizers on the narrow valley with the same budget
    lr = 0.02
    results = {
        "SGD": run(SGD(lr)),
        "SGD + Momentum": run(Momentum(lr, beta=0.9)),
        "RMSProp": run(RMSProp(lr=0.05)),
        "Adam": run(Adam(lr=0.1)),
    }
    print(f"{'optimizer':<16} final loss after 200 steps")
    for name, loss in results.items():
        print(f"{name:<16} {loss:.3e}")

    # Momentum should beat plain SGD on this ill-conditioned problem
    assert results["SGD + Momentum"] < results["SGD"]
    print("\nMomentum beats plain SGD on the narrow valley.")
    print("Optimizer checks passed.")
