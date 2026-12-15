"""Build the comparison table and plots from saved results. Reads only files that exist.

Inputs (written by train.py and evaluate.py):
    results/<name>/history.json
    results/<name>/test_report.json

Outputs:
    results/comparison.md, results/comparison.json
    results/learning_curves.png, results/per_class_f1.png
    results/confusion_<name>.png

Run from 04-cnn/image-classifier:
    python -m src.compare
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import CLASSES  # noqa: E402
from .utils import RESULTS_DIR, save_json  # noqa: E402


def load_runs() -> dict[str, dict]:
    """Return {name: {"summary": ..., "test": ...}} for every run that has a test report."""
    runs = {}
    for run_dir in sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir()):
        test_path = run_dir / "test_report.json"
        hist_path = run_dir / "history.json"
        if not test_path.exists() or not hist_path.exists():
            continue
        runs[run_dir.name] = {
            "summary": json.loads(hist_path.read_text()),  # run config + timing + per-epoch curves
            "test": json.loads(test_path.read_text()),
        }
    return runs


def comparison_rows(runs: dict[str, dict]) -> list[dict]:
    rows = []
    for name, r in runs.items():
        s, t = r["summary"], r["test"]
        h = s["history"]
        lat1 = next(x for x in t["latency"] if x["batch_size"] == 1)
        lat128 = next(x for x in t["latency"] if x["batch_size"] == 128)
        best_i = s["best_epoch"] - 1
        rows.append({
            "name": name,
            "kind": t["kind"],
            "pretrained": t["model_kwargs"].get("pretrained", False),
            "augment": s["augment"],
            "parameters": t["parameters"],
            "checkpoint_mb": t["checkpoint_size_mb"],
            "val_accuracy": t["val_accuracy"],
            "test_accuracy": t["test_accuracy"],
            "test_macro_f1": t["test_macro_f1"],
            "test_loss": t["test_loss"],
            "best_epoch": s["best_epoch"],
            "final_train_loss": h["train_loss"][-1],
            "final_val_loss": h["val_loss"][-1],
            "best_train_acc": h["train_acc"][best_i],
            "generalization_gap": h["train_acc"][-1] - h["val_acc"][-1],
            "mean_epoch_seconds": s["mean_epoch_seconds"],
            "total_train_seconds": s["total_train_seconds"],
            "latency_ms_per_image_bs1": lat1["median_ms_per_call"],
            "latency_ms_per_image_bs128": lat128["median_ms_per_image"],
            "throughput_img_s_bs128": lat128["throughput_img_per_s"],
            "device": t["device"],
            "top_confusions": t["top_confusions"][:3],
        })
    return rows


def write_markdown(rows: list[dict], path) -> None:
    header = ("| Model | Params | Test acc | Test macro-F1 | Val acc | Best epoch | Train time (s) "
              "| Latency bs=1 (ms) | Throughput bs=128 (img/s) | Checkpoint (MB) |")
    lines = [header, "|" + "---|" * 10]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['parameters']:,} | {r['test_accuracy'] * 100:.2f}% | "
            f"{r['test_macro_f1']:.4f} | {r['val_accuracy'] * 100:.2f}% | {r['best_epoch']} | "
            f"{r['total_train_seconds']:.0f} | {r['latency_ms_per_image_bs1']:.2f} | "
            f"{r['throughput_img_s_bs128']:.0f} | {r['checkpoint_mb']:.2f} |")
    path.write_text("\n".join(lines) + "\n")


def plot_learning_curves(runs: dict[str, dict], path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, r in runs.items():
        h = r["summary"]["history"]
        ep = h["epoch"]
        ax[0].plot(ep, h["train_loss"], "--", label=f"{name} train")
        ax[0].plot(ep, h["val_loss"], "-", label=f"{name} val")
        ax[1].plot(ep, h["train_acc"], "--", label=f"{name} train")
        ax[1].plot(ep, h["val_acc"], "-", label=f"{name} val")
    ax[0].set_title("Loss (dashed: train, solid: validation)")
    ax[1].set_title("Accuracy (dashed: train, solid: validation)")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    ax[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_per_class_f1(runs: dict[str, dict], path) -> None:
    names = list(runs)
    x = np.arange(len(CLASSES))
    width = 0.8 / max(1, len(names))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, name in enumerate(names):
        f1 = [c["f1"] for c in runs[name]["test"]["per_class"]]
        ax.bar(x + i * width - 0.4 + width / 2, f1, width, label=name)
    ax.set_xticks(x, CLASSES, rotation=30)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    ax.set_title("Per-class F1 on the test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(name: str, cm: list[list[int]], path) -> None:
    arr = np.array(cm)
    norm = arr / arr.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Row-normalized confusion matrix: {name}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    runs = load_runs()
    if not runs:
        raise SystemExit("No finished runs found in results/. Train and evaluate a model first.")
    rows = comparison_rows(runs)
    write_markdown(rows, RESULTS_DIR / "comparison.md")
    save_json(rows, RESULTS_DIR / "comparison.json")
    plot_learning_curves(runs, RESULTS_DIR / "learning_curves.png")
    plot_per_class_f1(runs, RESULTS_DIR / "per_class_f1.png")
    for name, r in runs.items():
        plot_confusion(name, r["test"]["confusion_matrix"], RESULTS_DIR / f"confusion_{name}.png")
    print((RESULTS_DIR / "comparison.md").read_text())


if __name__ == "__main__":
    main()
