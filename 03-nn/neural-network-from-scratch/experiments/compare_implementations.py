"""Controlled comparison: custom NumPy framework vs PyTorch on MNIST (Phase 2, section 12).

Both implementations get the same data split, architecture (784-128-64-10, ReLU),
optimizer (Adam, lr 1e-3), batch size (64), epochs, and seeds (0, 1, 2).
Each run executes in its own process so that peak memory is measured per run.

Run from the project root:
    python experiments/compare_implementations.py
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RESULTS = os.path.join(ROOT, "experiments", "results", "comparison")
EPOCHS = 10
LR = 1e-3
BATCH = 64
SEEDS = [0, 1, 2]


# ---------------------------------------------------------------- child runs
def run_numpy(seed: int) -> dict:
    from experiments.mnist import build_mlp, evaluate_split, train_model
    from experiments.mnist_data import load_splits

    X_tr, X_va, X_te, y_tr, y_va, y_te = load_splits(val_size=10_000, seed=0)
    model = build_mlp((128, 64), seed=seed)
    history, secs = train_model(model, X_tr, y_tr, X_va, y_va, lr=LR, batch_size=BATCH,
                                epochs=EPOCHS, seed=seed)
    model.predict(X_te)  # warm-up
    start = time.perf_counter()
    for _ in range(5):
        model.predict(X_te)
    inf_ms = (time.perf_counter() - start) / 5 * 1000
    test = evaluate_split(model, X_te, y_te)
    return {
        "impl": "numpy", "seed": seed, "device": "cpu",
        "train_seconds": secs,
        "inference_ms_10k": inf_ms,
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "test_loss": test["loss"],
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "train_loss_curve": history["train_loss"],
        "val_loss_curve": history["val_loss"],
    }


def run_torch(seed: int) -> dict:
    import torch
    from torch import nn

    from experiments.mnist_data import load_splits
    from experiments.mnist_pytorch import (accuracy_and_loss, build_model, inference_time,
                                           to_tensor, train)
    from nn.metrics import accuracy, macro_f1

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    X_tr, X_va, X_te, y_tr, y_va, y_te = load_splits(val_size=10_000, seed=0)
    Xtr, ytr = to_tensor(X_tr, y_tr, device)
    Xva, yva = to_tensor(X_va, y_va, device)
    Xte, yte = to_tensor(X_te, y_te, device)
    model = build_model().to(device)
    history, secs = train(model, Xtr, ytr, Xva, yva, LR, BATCH, EPOCHS, seed, device)
    te_loss, _ = accuracy_and_loss(model, Xte, yte, nn.CrossEntropyLoss())
    model.eval()
    with torch.no_grad():
        preds = model(Xte).argmax(dim=1).cpu().numpy()
    return {
        "impl": "pytorch", "seed": seed, "device": str(device),
        "train_seconds": secs,
        "inference_ms_10k": inference_time(model, Xte) * 1000,
        "test_accuracy": accuracy(y_te, preds),
        "test_macro_f1": macro_f1(y_te, preds, 10),
        "test_loss": te_loss,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "train_loss_curve": history["train_loss"],
        "val_loss_curve": history["val_loss"],
    }


def _peak_rss_mb() -> float:
    """Peak resident memory of the current process, in MB (ru_maxrss is bytes on macOS, KB on Linux)."""
    import resource

    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss / 1024 ** 2 if sys.platform == "darwin" else maxrss / 1024


def child_main(impl: str, seed: int) -> None:
    result = run_numpy(seed) if impl == "numpy" else run_torch(seed)
    result["peak_rss_mb"] = _peak_rss_mb()
    print("RESULT_JSON " + json.dumps(result))


# ---------------------------------------------------------------- parent run
def launch_isolated(impl: str, seed: int) -> dict:
    """Run one implementation in a fresh process. The child reports its own peak memory."""
    with tempfile.TemporaryFile(mode="w+") as out:
        completed = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--child", impl, "--seed", str(seed)],
            stdout=out, stderr=subprocess.STDOUT, cwd=ROOT,
        )
        out.seek(0)
        lines = [ln for ln in out.read().splitlines() if ln.startswith("RESULT_JSON ")]
    if completed.returncode != 0 or not lines:
        raise RuntimeError(f"{impl} seed {seed} failed (exit code {completed.returncode})")
    return json.loads(lines[-1][len("RESULT_JSON "):])


def count_code_lines(paths: list[str]) -> int:
    """Non-blank, non-comment, non-docstring lines, computed with the AST (not a string match)."""
    total = 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            source = f.read()
        tree = ast.parse(source)
        doc_lines: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
                    doc = node.body[0]
                    doc_lines.update(range(doc.lineno, doc.end_lineno + 1))
        for lineno, line in enumerate(source.splitlines(), start=1):
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and lineno not in doc_lines:
                total += 1
    return total


def framework_files() -> list[str]:
    nn_dir = os.path.join(ROOT, "nn")
    return [os.path.join(nn_dir, f) for f in
            ["layers.py", "activations.py", "losses.py", "optimizers.py", "models.py", "initializers.py"]]


def model_code_files() -> dict[str, list[str]]:
    """Lines needed to define and train the same model in each implementation (not tests, not plots)."""
    return {
        "numpy": framework_files() + [os.path.join(ROOT, "experiments", "mnist.py")],
        "pytorch": [os.path.join(ROOT, "experiments", "mnist_pytorch.py")],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the NumPy framework and PyTorch on MNIST.")
    parser.add_argument("--child", choices=["numpy", "pytorch"], help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child_main(args.child, args.seed)
        return
    run_all()


def run_all() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    runs = {"numpy": [], "pytorch": []}
    for impl in runs:
        for seed in SEEDS:
            print(f"running {impl} seed {seed} ...", flush=True)
            r = launch_isolated(impl, seed)
            runs[impl].append(r)
            print(f"  test_acc={r['test_accuracy']:.4f}  time={r['train_seconds']:.1f}s  "
                  f"peak_rss={r['peak_rss_mb']:.0f}MB  inference={r['inference_ms_10k']:.2f}ms")

    def mean_std(key, impl):
        vals = np.array([r[key] for r in runs[impl]], dtype=float)
        return float(vals.mean()), float(vals.std(ddof=1))

    lines_of_code = {k: count_code_lines(v) for k, v in model_code_files().items()}
    metrics = ["test_accuracy", "test_macro_f1", "test_loss", "final_train_loss",
               "final_val_loss", "train_seconds", "inference_ms_10k", "peak_rss_mb"]
    summary = {
        "config": {"epochs": EPOCHS, "lr": LR, "batch_size": BATCH, "seeds": SEEDS,
                   "architecture": "784-128-64-10 ReLU, Adam"},
        "aggregate": {impl: {m: dict(zip(["mean", "std"], mean_std(m, impl))) for m in metrics}
                      for impl in runs},
        "lines_of_code": lines_of_code,
        "runs": runs,
    }
    with open(os.path.join(RESULTS, "comparison.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n| metric | NumPy (mean ± std) | PyTorch (mean ± std) |")
    print("|---|---|---|")
    for m in metrics:
        n_m, n_s = mean_std(m, "numpy")
        p_m, p_s = mean_std(m, "pytorch")
        print(f"| {m} | {n_m:.4f} ± {n_s:.4f} | {p_m:.4f} ± {p_s:.4f} |")
    print(f"| lines of code (model + framework) | {lines_of_code['numpy']} | {lines_of_code['pytorch']} |")
    _plot(runs)
    print(f"\nsaved to {RESULTS}")


def _plot(runs: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for impl, color in [("numpy", "tab:blue"), ("pytorch", "tab:orange")]:
        for r in runs[impl]:
            epochs = range(1, len(r["val_loss_curve"]) + 1)
            label = impl if r["seed"] == SEEDS[0] else None
            axes[0].plot(epochs, r["val_loss_curve"], color=color, alpha=0.7, label=label)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("validation loss")
    axes[0].set_title("Validation loss (3 seeds each)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    labels = ["NumPy", "PyTorch"]
    times = [np.mean([r["train_seconds"] for r in runs[i]]) for i in ("numpy", "pytorch")]
    errs = [np.std([r["train_seconds"] for r in runs[i]], ddof=1) for i in ("numpy", "pytorch")]
    axes[1].bar(labels, times, yerr=errs, capsize=6, color=["tab:blue", "tab:orange"])
    axes[1].set_ylabel("training time, s")
    axes[1].set_title("Training time (mean ± std)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "comparison.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
