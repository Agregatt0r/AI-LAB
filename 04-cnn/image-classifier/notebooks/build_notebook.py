"""Generate notebooks/error_analysis.ipynb with nbformat (same pattern as 03-nn).

Run from 04-cnn/image-classifier:
    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/error_analysis.ipynb

The notebook reads results/<name>/test_report.json and history.json, and checkpoints/<name>.pt
for the misclassified-image gallery. It requires the test split from src.data (CIFAR-10).
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "error_analysis.ipynb"

CELLS = [
    ("markdown", """# Error analysis: CIFAR-10 classifiers

This notebook looks at **where** each model fails, not only how often. It uses the test predictions saved by `src.evaluate`. Run `python -m src.evaluate --name <model>` first."""),
    ("code", """import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))  # makes `src` importable from the notebook
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
runs = {p.name: json.loads((p / "test_report.json").read_text())
        for p in sorted(RESULTS.iterdir()) if (p / "test_report.json").exists()}
print("runs with test reports:", list(runs))"""),
    ("markdown", "## 1. Test accuracy and macro-F1 per model"),
    ("code", """for name, r in runs.items():
    print(f"{name:<20} acc={r['test_accuracy']:.4f} macro_f1={r['test_macro_f1']:.4f}")"""),
    ("markdown", "## 2. Per-class precision, recall and F1"),
    ("code", """for name, r in runs.items():
    print(f"\\n{name}")
    print(f"{'class':<12}{'P':>7}{'R':>7}{'F1':>7}{'n':>6}")
    for c in r["per_class"]:
        print(f"{c['class']:<12}{c['precision']:>7.3f}{c['recall']:>7.3f}{c['f1']:>7.3f}{c['support']:>6}")"""),
    ("markdown", "## 3. Most frequent confusions (true -> predicted)"),
    ("code", """for name, r in runs.items():
    print(name)
    for item in r["top_confusions"]:
        print(f"   {item['true']:>10} -> {item['predicted']:<10} {item['count']} images")"""),
    ("markdown", "## 4. Confusion matrices (row-normalized)"),
    ("code", """for name, r in runs.items():
    cm = np.array(r["confusion_matrix"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_title(name)
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.show()"""),
    ("markdown", """## 5. Misclassified test images

Shows the test images the best model gets wrong. Look for label ambiguity (for example cat/dog at 32×32), blur, and objects that differ from typical training examples."""),
    ("code", """import torch

from src.data import load_splits
from src.evaluate import load_checkpoint, predict_logits
from src.utils import get_device

best = max(runs, key=lambda n: runs[n]["test_accuracy"])
device = get_device()
model, ckpt = load_checkpoint(best, device)
x_test, y_test = load_splits()["test"]
logits = predict_logits(model, x_test, device, ckpt["normalization"])
preds = logits.argmax(1)
wrong = torch.nonzero(preds != y_test).flatten()
print(best, "errors:", len(wrong), "of", len(y_test))

show = wrong[:24]
fig, axes = plt.subplots(4, 6, figsize=(10, 7.5))
for ax, i in zip(axes.flat, show):
    ax.imshow(x_test[i].permute(1, 2, 0).numpy())
    ax.set_title(f"true {CLASSES[y_test[i]]}\\npred {CLASSES[preds[i]]}", fontsize=8)
    ax.axis("off")
for ax in list(axes.flat)[len(show):]:
    ax.axis("off")
plt.tight_layout()
plt.show()"""),
    ("markdown", """## 6. Confidence of wrong predictions

A confidently wrong model is more worrying than an unsure one. Compare confidence on errors with confidence on correct predictions."""),
    ("code", """probs = torch.softmax(logits, dim=1)
conf = probs.max(dim=1).values
correct_mask = preds == y_test
print(f"mean confidence, correct: {conf[correct_mask].mean():.3f}")
print(f"mean confidence, wrong  : {conf[~correct_mask].mean():.3f}")
plt.hist(conf[correct_mask].numpy(), bins=20, alpha=0.6, label="correct")
plt.hist(conf[~correct_mask].numpy(), bins=20, alpha=0.6, label="wrong")
plt.xlabel("max softmax probability")
plt.legend()
plt.show()"""),
    ("markdown", """## 7. Learning curves and overfitting

The gap between training and validation accuracy shows overfitting. The ablation runs isolate BatchNorm, Dropout and augmentation."""),
    ("code", """fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name in runs:
    h = json.loads((RESULTS / name / "history.json").read_text())["history"]
    ax[0].plot(h["epoch"], h["val_loss"], label=f"{name} val")
    ax[0].plot(h["epoch"], h["train_loss"], "--", label=f"{name} train")
    ax[1].plot(h["epoch"], h["val_acc"], label=f"{name} val")
    ax[1].plot(h["epoch"], h["train_acc"], "--", label=f"{name} train")
ax[0].set_title("loss")
ax[1].set_title("accuracy")
for a in ax:
    a.set_xlabel("epoch")
    a.grid(alpha=0.3)
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.show()"""),
    ("markdown", """## 8. Conclusions

Fill in after running the notebook. Write only what the outputs above support: which classes are confused, whether errors are confident, and whether augmentation reduced the train/validation gap."""),
]


def build() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    for kind, source in CELLS:
        cell = nbf.v4.new_markdown_cell(source) if kind == "markdown" else nbf.v4.new_code_cell(source)
        nb.cells.append(cell)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
