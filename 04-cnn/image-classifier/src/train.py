"""Training loop shared by all three models, so that comparisons are fair.

Common recipe (identical for MLP, CNN and ResNet unless a flag says otherwise):
- train split only for gradient updates; val split for model selection (best val accuracy);
- SGD with Nesterov momentum 0.9, weight decay 5e-4, batch size 128;
- linear warmup (1 epoch) then cosine decay to 0;
- random crop + horizontal flip augmentation on the train split (can be disabled);
- the test set is never touched here.

Outputs:
- checkpoints/<name>.pt         best weights + config (weights are not committed to Git)
- results/<name>/history.json   per-epoch train/val loss and accuracy, timing
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

from .data import load_splits
from .evaluate import evaluate_model
from .models import build_model
from .transforms import normalize, random_crop_flip
from .utils import CHECKPOINT_DIR, RESULTS_DIR, count_parameters, get_device, save_json, set_seed, synchronize

DEFAULTS = dict(batch_size=128, epochs=30, lr=0.1, momentum=0.9, weight_decay=5e-4,
                warmup_epochs=1, seed=0)


def lr_at(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    """Linear warmup to base_lr, then cosine decay to 0."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))


def train_one_epoch(model, optimizer, x_tr, y_tr, device, stats, augment, batch_size,
                    lr, total_steps, warmup_steps, step):
    """One pass over the training split. Returns (loss, acc, seconds, next_step)."""
    model.train()
    t0 = time.perf_counter()
    perm = torch.randperm(len(x_tr))
    loss_sum, correct, seen = 0.0, 0, 0
    for s in range(0, len(x_tr), batch_size):
        idx = perm[s:s + batch_size]
        xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
        if augment:
            xb = random_crop_flip(xb)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, total_steps, warmup_steps, lr)
        logits = model(normalize(xb, stats))
        loss = F.cross_entropy(logits, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        loss_sum += loss.item() * len(idx)
        correct += (logits.argmax(1) == yb).sum().item()
        seen += len(idx)
    synchronize(device)
    return loss_sum / seen, correct / seen, time.perf_counter() - t0, step


def train(name: str, kind: str, model_kwargs: dict, stats: str = "cifar", augment: bool = True,
          lr: float = DEFAULTS["lr"], epochs: int = DEFAULTS["epochs"],
          batch_size: int = DEFAULTS["batch_size"], seed: int = DEFAULTS["seed"],
          device_name: str | None = None) -> dict:
    set_seed(seed)
    device = get_device(device_name)
    splits = load_splits()
    x_tr, y_tr = splits["train"]
    x_va, y_va = splits["val"]

    model = build_model(kind, **model_kwargs).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=DEFAULTS["momentum"],
                                weight_decay=DEFAULTS["weight_decay"], nesterov=True)
    steps_per_epoch = math.ceil(len(x_tr) / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = DEFAULTS["warmup_epochs"] * steps_per_epoch

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "epoch_seconds": [], "lr": []}
    best = {"val_acc": -1.0, "epoch": -1}
    ckpt_path = CHECKPOINT_DIR / f"{name}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    total_start = time.perf_counter()
    step = 0

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, sec, step = train_one_epoch(
            model, optimizer, x_tr, y_tr, device, stats, augment, batch_size,
            lr, total_steps, warmup_steps, step)
        va_loss, va_acc = evaluate_model(model, x_va, y_va, device, stats)
        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["epoch_seconds"].append(sec)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        print(f"[{name}] epoch {epoch:>2}/{epochs} train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} time={sec:.1f}s", flush=True)

        if va_acc > best["val_acc"]:
            best = {"val_acc": va_acc, "epoch": epoch}
            torch.save({"state_dict": model.state_dict(), "kind": kind, "model_kwargs": model_kwargs,
                        "normalization": stats, "best_epoch": epoch, "val_acc": va_acc,
                        "config": {"lr": lr, "epochs": epochs, "batch_size": batch_size,
                                   "augment": augment, "seed": seed}},
                       ckpt_path)

    total_seconds = time.perf_counter() - total_start
    summary = {"name": name, "kind": kind, "model_kwargs": model_kwargs, "normalization": stats,
               "augment": augment, "lr": lr, "epochs": epochs, "batch_size": batch_size, "seed": seed,
               "device": str(device), "parameters": count_parameters(model),
               "best_epoch": best["epoch"], "best_val_acc": best["val_acc"],
               "total_train_seconds": total_seconds,
               "mean_epoch_seconds": sum(history["epoch_seconds"]) / len(history["epoch_seconds"]),
               "history": history}
    save_json(summary, RESULTS_DIR / name / "history.json")
    print(f"[{name}] best val_acc={best['val_acc']:.4f} at epoch {best['epoch']} "
          f"| total {total_seconds:.1f}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one model with the shared recipe.")
    parser.add_argument("--kind", choices=["mlp", "cnn", "resnet"], required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--stats", choices=["cifar", "imagenet"], default="cifar")
    parser.add_argument("--pretrained", action="store_true", help="ImageNet weights (ResNet only)")
    parser.add_argument("--model-kwargs", default="{}", help="JSON dict for the model constructor")
    args = parser.parse_args()

    model_kwargs = json.loads(args.model_kwargs)
    if args.kind == "resnet":
        model_kwargs.setdefault("pretrained", args.pretrained)
    train(args.name, args.kind, model_kwargs, stats=args.stats, augment=not args.no_augment,
          lr=args.lr, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
          device_name=args.device)


if __name__ == "__main__":
    main()
