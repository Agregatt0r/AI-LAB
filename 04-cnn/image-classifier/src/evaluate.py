"""Evaluation utilities and the test-set report.

Run from the project root (after training):
    python -m src.evaluate --name cnn_base

Test metrics are computed only here, once per final model. Training never reads the test set.
Latency protocol (same for every model): model.eval(), torch.inference_mode(), the same device,
the same preprocessing (uint8 -> normalize), and device synchronization before stopping the clock.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch
import torch.nn.functional as F

from .data import CLASSES, load_splits
from .models import build_model
from .transforms import normalize
from .utils import CHECKPOINT_DIR, RESULTS_DIR, count_parameters, get_device, save_json, synchronize


@torch.inference_mode()
def predict_logits(model, x_uint8: torch.Tensor, device, stats: str = "cifar", batch_size: int = 500):
    model.eval()
    outs = []
    for s in range(0, len(x_uint8), batch_size):
        xb = normalize(x_uint8[s:s + batch_size].to(device), stats)
        outs.append(model(xb).float().cpu())
    return torch.cat(outs)


def evaluate_model(model, x_uint8: torch.Tensor, y: torch.Tensor, device,
                   stats: str = "cifar") -> tuple[float, float]:
    """Cross-entropy loss and accuracy on a split."""
    logits = predict_logits(model, x_uint8, device, stats)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    """cm[i, j] = number of images with true class i predicted as j."""
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    cm.index_put_((y_true, y_pred), torch.ones_like(y_true), accumulate=True)
    return cm


def per_class_metrics(cm: torch.Tensor) -> list[dict]:
    tp = cm.diag().double()
    precision = tp / cm.sum(0).double().clamp(min=1)
    recall = tp / cm.sum(1).double().clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return [
        {"class": CLASSES[k], "precision": precision[k].item(), "recall": recall[k].item(),
         "f1": f1[k].item(), "support": int(cm[k].sum())}
        for k in range(len(CLASSES))
    ]


def top_confusions(cm: torch.Tensor, n: int = 5) -> list[dict]:
    off = cm.clone()
    off.fill_diagonal_(0)
    flat = torch.argsort(off.flatten(), descending=True)[:n]
    return [{"true": CLASSES[int(i // off.shape[1])], "predicted": CLASSES[int(i % off.shape[1])],
             "count": int(off.flatten()[i])} for i in flat]


@torch.inference_mode()
def measure_latency(model, device, stats: str, x_sample: torch.Tensor,
                    batch_size: int, repeats: int, warmup: int = 10) -> dict:
    """Median and p95 time per forward call (preprocessing included), and throughput."""
    model.eval()
    batch = x_sample[:batch_size].to(device)

    def run_once():
        out = model(normalize(batch, stats))
        synchronize(device)
        return out

    for _ in range(warmup):
        run_once()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_once()
        times.append(time.perf_counter() - t0)
    times.sort()
    median = statistics.median(times)
    p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
    return {"batch_size": batch_size, "repeats": repeats,
            "median_ms_per_call": median * 1000, "p95_ms_per_call": p95 * 1000,
            "median_ms_per_image": median * 1000 / batch_size,
            "throughput_img_per_s": batch_size / median}


def load_checkpoint(name: str, device) -> tuple[torch.nn.Module, dict]:
    path = CHECKPOINT_DIR / f"{name}.pt"
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["kind"], **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def evaluate_test(name: str) -> dict:
    device = get_device()
    model, ckpt = load_checkpoint(name, device)
    stats = ckpt["normalization"]
    x_test, y_test = load_splits()["test"]

    logits = predict_logits(model, x_test, device, stats)
    preds = logits.argmax(1)
    loss = F.cross_entropy(logits, y_test).item()
    acc = (preds == y_test).float().mean().item()
    cm = confusion_matrix(y_test, preds)
    per_class = per_class_metrics(cm)
    macro_f1 = sum(c["f1"] for c in per_class) / len(per_class)

    latency = [measure_latency(model, device, stats, x_test, batch_size=1, repeats=200),
               measure_latency(model, device, stats, x_test, batch_size=128, repeats=30)]
    report = {
        "name": name, "kind": ckpt["kind"], "device": str(device),
        "model_kwargs": ckpt["model_kwargs"], "normalization": stats,
        "best_epoch": ckpt["best_epoch"], "val_accuracy": ckpt["val_acc"],
        "test_loss": loss, "test_accuracy": acc, "test_macro_f1": macro_f1,
        "per_class": per_class, "top_confusions": top_confusions(cm),
        "confusion_matrix": cm.tolist(),
        "parameters": count_parameters(model),
        "checkpoint_size_mb": os.path.getsize(CHECKPOINT_DIR / f"{name}.pt") / 1e6,
        "latency": latency,
    }
    save_json(report, RESULTS_DIR / name / "test_report.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint on the test set.")
    parser.add_argument("--name", required=True, help="checkpoint name (checkpoints/<name>.pt)")
    args = parser.parse_args()
    report = evaluate_test(args.name)
    print(f"{report['name']}: test_acc={report['test_accuracy']:.4f} "
          f"macro_f1={report['test_macro_f1']:.4f} params={report['parameters']:,}")
    for row in report["latency"]:
        print(f"  batch={row['batch_size']:<4} median={row['median_ms_per_call']:.2f} ms/call "
              f"throughput={row['throughput_img_per_s']:.0f} img/s")
    print("top confusions:", report["top_confusions"][:3])


if __name__ == "__main__":
    main()
