"""MNIST with PyTorch: the same architecture, data split, and hyperparameters as experiments/mnist.py.

Compares against the from-scratch NumPy framework on test accuracy, validation loss,
training time, inference time, and gradient agreement on identical weights.

Run from the project root:
    python experiments/mnist_pytorch.py --epochs 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
from torch import nn

from experiments.mnist_data import load_splits

RESULTS = os.path.join(ROOT, "experiments", "results", "mnist_pytorch")


def build_model() -> nn.Module:
    """Same architecture as experiments/mnist.py: 784 -> 128 -> 64 -> 10 with ReLU."""
    return nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10),  # logits; CrossEntropyLoss applies softmax internally
    )


def to_tensor(X, y, device):
    return (torch.tensor(X, dtype=torch.float32, device=device),
            torch.tensor(y, dtype=torch.long, device=device))


def accuracy_and_loss(model, X, y, loss_fn):
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = loss_fn(logits, y).item()
        acc = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, acc


def train(model, Xtr, ytr, Xva, yva, lr, batch_size, epochs, seed, device):
    torch.manual_seed(seed)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = Xtr.shape[0]
    history = {"train_loss": [], "val_loss": []}
    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        total, seen = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            seen += len(idx)
        history["train_loss"].append(total / seen)
        history["val_loss"].append(accuracy_and_loss(model, Xva, yva, loss_fn)[0])
    if device.type == "mps":
        torch.mps.synchronize()
    return history, time.perf_counter() - start


def inference_time(model, X, repeats=5) -> float:
    model.eval()
    with torch.no_grad():
        model(X)  # warm-up
        start = time.perf_counter()
        for _ in range(repeats):
            model(X)
    return (time.perf_counter() - start) / repeats


def gradient_agreement() -> float:
    """Copy NumPy weights into PyTorch, run the same batch through both, compare every gradient (float64)."""
    from nn.activations import ReLU
    from nn.layers import Linear
    from nn.losses import CrossEntropyLoss
    from nn.models import Sequential

    rng = np.random.default_rng(0)
    X = rng.random((32, 784))
    y = rng.integers(0, 10, size=32)

    np_model = Sequential(Linear(784, 128, seed=0), ReLU(), Linear(128, 64, seed=1),
                          ReLU(), Linear(64, 10, seed=2))
    loss = CrossEntropyLoss()
    loss.forward(np_model.forward(X), y)
    np_model.backward(loss.backward())
    np_grads = np_model.gradients()  # [dW1, db1, dW2, db2, dW3, db3] in (in, out) layout

    pt_model = build_model().double()
    linears = [m for m in pt_model if isinstance(m, nn.Linear)]
    for layer, src in zip(linears, [np_model.layers[0], np_model.layers[2], np_model.layers[4]]):
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(src.W.T))  # PyTorch stores (out, in)
            layer.bias.copy_(torch.tensor(src.b))
    nn.CrossEntropyLoss()(pt_model(torch.tensor(X)), torch.tensor(y)).backward()
    pt_grads = []
    for layer in linears:
        pt_grads += [layer.weight.grad.T.numpy(), layer.bias.grad.numpy()]
    return max(float(np.max(np.abs(a - b))) for a, b in zip(np_grads, pt_grads))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PyTorch MLP on MNIST.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}, torch {torch.__version__}")
    os.makedirs(RESULTS, exist_ok=True)

    X_tr, X_va, X_te, y_tr, y_va, y_te = load_splits(val_size=10_000, seed=0)
    Xtr, ytr = to_tensor(X_tr, y_tr, device)
    Xva, yva = to_tensor(X_va, y_va, device)
    Xte, yte = to_tensor(X_te, y_te, device)

    model = build_model().to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters())}")
    history, secs = train(model, Xtr, ytr, Xva, yva, args.lr, args.batch_size,
                          args.epochs, args.seed, device)
    loss_fn = nn.CrossEntropyLoss()
    va_loss, va_acc = accuracy_and_loss(model, Xva, yva, loss_fn)
    te_loss, te_acc = accuracy_and_loss(model, Xte, yte, loss_fn)
    inf = inference_time(model, Xte)
    grad_diff = gradient_agreement()

    print(f"training time: {secs:.1f}s   inference (10k test images): {inf * 1000:.1f} ms")
    print(f"validation: accuracy={va_acc:.4f} loss={va_loss:.4f}")
    print(f"test:       accuracy={te_acc:.4f} loss={te_loss:.4f}")
    print(f"max |grad_numpy - grad_torch| on identical weights: {grad_diff:.2e}")

    summary = {
        "device": str(device),
        "epochs": args.epochs,
        "train_seconds": round(secs, 2),
        "inference_ms_10k": round(inf * 1000, 2),
        "validation": {"loss": va_loss, "accuracy": va_acc},
        "test": {"loss": te_loss, "accuracy": te_acc},
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "val_loss_per_epoch": history["val_loss"],
        "max_gradient_difference_vs_numpy": grad_diff,
    }
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved to {RESULTS}")


if __name__ == "__main__":
    main()
