# Practice: Learning rate schedules and their effect on convergence
# Problem: minimize f(w) = (w - 3)^2 with gradient descent.

import math


def step_decay(lr0, epoch, drop=0.5, every=10):
    return lr0 * drop ** (epoch // every)


def exponential_decay(lr0, epoch, k=0.05):
    return lr0 * math.exp(-k * epoch)


def cosine_annealing(lr0, epoch, total, lr_min=0.0):
    return lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * epoch / total))


def run_gd(schedule, epochs=50, w0=0.0):
    w = w0
    for t in range(epochs):
        grad = 2 * (w - 3.0)   # f'(w) for f(w) = (w - 3)^2
        w -= schedule(t) * grad
    return w, (w - 3.0) ** 2


if __name__ == "__main__":
    lr0 = 0.4
    print(f"lr0 = {lr0}, 50 epochs on f(w) = (w-3)^2\n")

    # Schedules
    assert math.isclose(step_decay(lr0, 0), 0.4)
    assert math.isclose(step_decay(lr0, 10), 0.2)
    assert math.isclose(step_decay(lr0, 25), 0.1)
    assert math.isclose(cosine_annealing(lr0, 0, 50), lr0)
    assert math.isclose(cosine_annealing(lr0, 50, 50), 0.0, abs_tol=1e-12)

    results = {
        "constant": run_gd(lambda t: lr0),
        "step decay": run_gd(lambda t: step_decay(lr0, t)),
        "exponential": run_gd(lambda t: exponential_decay(lr0, t)),
        "cosine": run_gd(lambda t: cosine_annealing(lr0, t, 50)),
    }
    for name, (w, loss) in results.items():
        print(f"{name:<12} w = {w:.4f}, loss = {loss:.2e}")

    # Too large constant LR diverges on this quadratic (lr > 1 for f=(w-3)^2)
    w_big, loss_big = run_gd(lambda t: 1.1, epochs=20)
    print(f"\nconstant lr=1.1 diverges: loss = {loss_big:.2e}")
    assert loss_big > 1e3
    print("Learning rate schedule checks passed.")
