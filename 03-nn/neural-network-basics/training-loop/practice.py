# Practice: One full training step on a single linear neuron
# Steps: prediction → loss → gradients → weight update
# Model: y_hat = w*x + b,  Loss: L = (y_hat - y)^2

import numpy as np


def forward(x, w, b):
    return w * x + b


def mse_loss(y_hat, y):
    return (y_hat - y) ** 2


def gradients(x, y_hat, y):
    dL_dyhat = 2.0 * (y_hat - y)
    dL_dw = dL_dyhat * x
    dL_db = dL_dyhat
    return dL_dw, dL_db


if __name__ == "__main__":
    x, y = 2.0, 3.0
    w, b = 0.5, 0.0
    lr = 0.05

    # 1. Prediction
    y_hat = forward(x, w, b)
    print(f"1. Prediction: y_hat = {y_hat:.2f}")

    # 2. Loss
    loss = mse_loss(y_hat, y)
    print(f"2. Loss:       L = {loss:.2f}")
    assert np.isclose(loss, 4.0)

    # 3. Gradients
    dw, db = gradients(x, y_hat, y)
    print(f"3. Gradients:  dL/dw = {dw:.2f}, dL/db = {db:.2f}")
    assert np.isclose(dw, -8.0) and np.isclose(db, -4.0)

    # 4. Update
    w = w - lr * dw
    b = b - lr * db
    print(f"4. Update:     w = {w:.2f}, b = {b:.2f}")
    assert np.isclose(w, 0.9) and np.isclose(b, 0.2)

    # Check that the loss actually decreased
    y_hat_new = forward(x, w, b)
    loss_new = mse_loss(y_hat_new, y)
    print(f"\nNew prediction: {y_hat_new:.2f}, new loss: {loss_new:.2f}")
    assert loss_new < loss

    # Repeat for several iterations to show convergence
    print("\n--- 50 iterations ---")
    for step in range(1, 51):
        y_hat = forward(x, w, b)
        dw, db = gradients(x, y_hat, y)
        w -= lr * dw
        b -= lr * db
        if step % 10 == 0:
            print(f"iter {step:2d}: loss = {mse_loss(forward(x, w, b), y):.6f}")

    assert mse_loss(forward(x, w, b), y) < 1e-6
    print("Training converged: prediction is close to the target.")
