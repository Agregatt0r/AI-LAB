"""MNIST with the from-scratch framework.

Pipeline:
    load MNIST -> normalize to [0, 1] -> flatten to 784 -> train/val/test split
    -> Sequential MLP with CrossEntropyLoss + Adam -> metrics, confusion matrix,
    misclassified examples -> save model -> inference on new images.

Run from the project root:
    python experiments/mnist.py                 # main model (2 hidden layers, 128/64)
    python experiments/mnist.py --sweep         # also run layers/width/lr/batch sweeps
    python experiments/mnist.py --epochs 5      # shorter run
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

from experiments.mnist_data import load_splits, preprocess  # noqa: E402
from nn.activations import ReLU  # noqa: E402
from nn.layers import Linear  # noqa: E402
from nn.losses import CrossEntropyLoss  # noqa: E402
from nn.metrics import accuracy, confusion_matrix, macro_f1, per_class_precision_recall_f1  # noqa: E402
from nn.models import Sequential  # noqa: E402
from nn.optimizers import Adam  # noqa: E402
from nn.utils import plot_history  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "mnist")
MODEL_PATH = os.path.join(ROOT, "models", "mnist_mlp.npz")
NUM_CLASSES = 10


def build_mlp(hidden: tuple[int, ...] = (128, 64), seed: int = 0) -> Sequential:
    """784 -> hidden layers with ReLU -> 10 logits. Softmax is inside CrossEntropyLoss."""
    layers = []
    d_in = 784
    for i, width in enumerate(hidden):
        layers += [Linear(d_in, width, init="he", seed=seed + i), ReLU()]
        d_in = width
    layers.append(Linear(d_in, NUM_CLASSES, init="xavier", seed=seed + len(hidden)))
    return Sequential(*layers)


def train_model(model, X, y, X_val, y_val, lr, batch_size, epochs, seed=0, verbose=False):
    """Train with Adam and return (history, wall-clock seconds)."""
    start = time.perf_counter()
    history = model.fit(
        X, y, CrossEntropyLoss(), Adam(lr=lr),
        epochs=epochs, batch_size=batch_size,
        X_val=X_val, y_val=y_val, seed=seed, verbose=verbose,
    )
    return history, time.perf_counter() - start


def evaluate_split(model, X, y) -> dict:
    """Loss, accuracy, and macro F1. Predicted class = argmax over logits."""
    logits = model.predict(X)
    preds = np.argmax(logits, axis=1)
    return {
        "loss": float(CrossEntropyLoss().forward(logits, y)),
        "accuracy": accuracy(y, preds),
        "macro_f1": macro_f1(y, preds, NUM_CLASSES),
    }


def run_sweep(X_tr, y_tr, X_va, y_va, epochs: int) -> dict:
    """Vary one factor at a time around the baseline and record validation accuracy."""
    results: dict[str, list] = {}

    def run(label, hidden, lr, batch):
        model = build_mlp(hidden, seed=0)
        _, secs = train_model(model, X_tr, y_tr, X_va, y_va, lr=lr, batch_size=batch, epochs=epochs)
        acc = evaluate_split(model, X_va, y_va)["accuracy"]
        return {"label": label, "hidden": list(hidden), "lr": lr, "batch": batch,
                "val_accuracy": acc, "seconds": round(secs, 1)}

    print("\n[sweep] number of hidden layers (width 128 each)")
    results["layers"] = [run(f"{n} layer(s)", (128,) * n, 1e-3, 64) for n in (1, 2, 3)]
    print("[sweep] neurons per hidden layer (2 layers)")
    results["width"] = [run(f"{w} neurons", (w, w), 1e-3, 64) for w in (32, 128, 256)]
    print("[sweep] Adam learning rate")
    results["lr"] = [run(f"lr={lr}", (128, 64), lr, 64) for lr in (1e-2, 1e-3, 1e-4)]
    print("[sweep] batch size")
    results["batch"] = [run(f"batch={b}", (128, 64), 1e-3, b) for b in (16, 64, 256)]

    for group, rows in results.items():
        for r in rows:
            print(f"  {group:<7} {r['label']:<14} val_acc={r['val_accuracy']:.4f}  time={r['seconds']}s")
    return results


def _plot_confusion(cm: np.ndarray, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_misclassified(X, y_true, y_pred, path: str, n: int = 16) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wrong = np.where(y_true != y_pred)[0][:n]
    cols = 8
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.6))
    flat_axes = np.atleast_1d(axes).ravel()
    for ax in flat_axes:
        ax.axis("off")
    for ax, idx in zip(flat_axes, wrong):
        ax.imshow(X[idx].reshape(28, 28), cmap="gray")
        ax.set_title(f"true {y_true[idx]} / pred {y_pred[idx]}", fontsize=7)
    fig.suptitle("Misclassified test images")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def predict_new_images(model: Sequential, images: np.ndarray):
    """Inference on raw images (N, 28, 28) uint8 or flat (N, 784). Returns (classes, probabilities)."""
    X = preprocess(images)
    logits = model.predict(X)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    return np.argmax(probs, axis=1), probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the from-scratch MLP on MNIST.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sweep", action="store_true", help="run hyperparameter sweeps")
    parser.add_argument("--sweep-epochs", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    print("Loading MNIST ...")
    X_tr, X_va, X_te, y_tr, y_va, y_te = load_splits(val_size=10_000, seed=0)
    print(f"train {X_tr.shape}, val {X_va.shape}, test {X_te.shape}")
    print(f"class counts (train): {np.bincount(y_tr, minlength=NUM_CLASSES).tolist()}")

    model = build_mlp((128, 64), seed=0)
    print(f"\nTraining MLP 784-128-64-10 for {args.epochs} epochs (Adam lr={args.lr}, batch={args.batch_size})")
    history, secs = train_model(model, X_tr, y_tr, X_va, y_va,
                                lr=args.lr, batch_size=args.batch_size, epochs=args.epochs, verbose=True)
    print(f"training time: {secs:.1f}s")
    plot_history(history, os.path.join(RESULTS, "loss_curves.png"), title="MNIST training / validation loss")

    val_metrics = evaluate_split(model, X_va, y_va)
    test_metrics = evaluate_split(model, X_te, y_te)
    print(f"\nvalidation: accuracy={val_metrics['accuracy']:.4f}  macro F1={val_metrics['macro_f1']:.4f}")
    print(f"test:       accuracy={test_metrics['accuracy']:.4f}  macro F1={test_metrics['macro_f1']:.4f}")

    test_pred = np.argmax(model.predict(X_te), axis=1)
    cm = confusion_matrix(y_te, test_pred, NUM_CLASSES)
    print("per-class F1 (test):", np.round(per_class_precision_recall_f1(cm)["f1"], 3).tolist())
    _plot_confusion(cm, os.path.join(RESULTS, "confusion_matrix.png"))
    _plot_misclassified(X_te, y_te, test_pred, os.path.join(RESULTS, "misclassified.png"))

    model.save(MODEL_PATH)
    print(f"\nmodel saved to {MODEL_PATH}")
    restored = build_mlp((128, 64), seed=123)
    restored.load(MODEL_PATH)
    assert np.array_equal(np.argmax(restored.predict(X_te[:500]), axis=1), test_pred[:500])
    print("reloaded model reproduces the same test predictions")

    summary = {
        "config": {"hidden": [128, 64], "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size},
        "train_seconds": round(secs, 1),
        "validation": val_metrics,
        "test": test_metrics,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
    }
    if args.sweep:
        summary["sweep"] = run_sweep(X_tr, y_tr, X_va, y_va, epochs=args.sweep_epochs)
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"results saved to {RESULTS}")


if __name__ == "__main__":
    main()
