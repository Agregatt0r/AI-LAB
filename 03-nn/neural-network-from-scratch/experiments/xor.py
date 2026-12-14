"""Train the framework on XOR with SGD+momentum and Adam, and plot training curves.

Run from the project root:
    python experiments/xor.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn.activations import Sigmoid, Tanh  # noqa: E402
from nn.layers import Linear  # noqa: E402
from nn.losses import BCELoss  # noqa: E402
from nn.models import Sequential  # noqa: E402
from nn.optimizers import SGD, Adam  # noqa: E402
from nn.utils import plot_history  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def build_model(seed: int) -> Sequential:
    return Sequential(
        Linear(2, 8, init="xavier", seed=seed),
        Tanh(),
        Linear(8, 1, init="xavier", seed=seed + 1),
        Sigmoid(),
    )


def main() -> None:
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])

    results = {}
    for name, optimizer in [("SGD+momentum", SGD(lr=0.5, momentum=0.9)), ("Adam", Adam(lr=0.05))]:
        model = build_model(seed=0)
        history = model.fit(X, y, BCELoss(), optimizer, epochs=2000, batch_size=None, seed=0)
        acc = np.mean(model.predict_classes(X) == y.ravel().astype(int))
        results[name] = (history, acc)
        print(f"{name:<14} final loss = {history['train_loss'][-1]:.6f}  accuracy = {acc:.2f}")
        print(f"{'':<14} predictions = {np.round(model.predict(X).ravel(), 4)}")
        plot_history(history, os.path.join(RESULTS, f"xor_{name.lower().replace('+', '_')}.png"),
                     title=f"XOR training ({name})")

    for name, (history, acc) in results.items():
        assert acc == 1.0, f"{name} failed to solve XOR"
    print(f"\nPlots saved to {RESULTS}")


if __name__ == "__main__":
    main()
