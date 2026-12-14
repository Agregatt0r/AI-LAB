"""Generate notebooks/training_analysis.ipynb from the cells below (nbformat, no manual JSON editing).

Run from the project root:
    python notebooks/build_notebook.py
Then execute it so outputs are stored in the .ipynb (see README).
"""

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "training_analysis.ipynb")

cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# Training Analysis: MNIST with the from-scratch framework

Analysis of the MLP trained with `nn/` (NumPy only) on MNIST:

1. Data: class balance and examples
2. Training and validation loss curves
3. Test metrics, confusion matrix, and misclassified digits
4. Effect of depth, width, learning rate, and batch size
5. Seed variance: is a 0.2% difference meaningful?
6. Inference on new images

Results come from `experiments/mnist.py` (saved in `experiments/results/mnist/`).
""")

code("""
import json
import sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "nn").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from mnist_data import load_splits
from mnist import build_mlp, train_model, evaluate_split, predict_new_images, MODEL_PATH, RESULTS
from nn.metrics import confusion_matrix, per_class_precision_recall_f1

RESULTS_DIR = Path(RESULTS)
summary = json.loads((RESULTS_DIR / "summary.json").read_text())
print("Saved run config:", summary["config"])
""")

md("## 1. Data\n\nMNIST has 60,000 training images. We hold out 10,000 for validation, so the model trains on 50,000. The 10,000 test images are used only at the end.")

code("""
X_tr, X_va, X_te, y_tr, y_va, y_te = load_splits(val_size=10_000, seed=0)
print("shapes:", X_tr.shape, X_va.shape, X_te.shape)
print("pixel range:", X_tr.min(), "-", X_tr.max())

fig, axes = plt.subplots(2, 10, figsize=(12, 3))
for d in range(10):
    idx = np.where(y_tr == d)[0][0]
    axes[0, d].imshow(X_tr[idx].reshape(28, 28), cmap="gray")
    axes[0, d].set_title(str(d))
    axes[0, d].axis("off")
axes[1, 0].bar(range(10), np.bincount(y_tr, minlength=10))
axes[1, 0].set_title("train class counts")
for ax in axes[1, 1:]:
    ax.axis("off")
plt.tight_layout()
plt.show()
""")

md("## 2. Training and validation loss\n\nThe training loss keeps falling, while the validation loss stops improving after a few epochs. The gap between the two curves is the overfitting signal from `regularization/overfitting-and-splits`.")

code("""
img = mpimg.imread(RESULTS_DIR / "loss_curves.png")
plt.figure(figsize=(8, 4.5))
plt.imshow(img)
plt.axis("off")
plt.show()

print(f"final train loss: {summary['final_train_loss']:.4f}")
print(f"final val loss:   {summary['final_val_loss']:.4f}")
""")

md("## 3. Test metrics, confusion matrix, errors")

code("""
print(f"validation: accuracy={summary['validation']['accuracy']:.4f}  macro F1={summary['validation']['macro_f1']:.4f}")
print(f"test:       accuracy={summary['test']['accuracy']:.4f}  macro F1={summary['test']['macro_f1']:.4f}")

model = build_mlp((128, 64), seed=123)
model.load(MODEL_PATH)
test_pred = np.argmax(model.predict(X_te), axis=1)

cm = confusion_matrix(y_te, test_pred, 10)
pr = per_class_precision_recall_f1(cm)
for d in range(10):
    print(f"digit {d}: precision={pr['precision'][d]:.3f}  recall={pr['recall'][d]:.3f}  f1={pr['f1'][d]:.3f}")

off = cm.copy()
np.fill_diagonal(off, 0)
i, j = np.unravel_index(np.argmax(off), off.shape)
print(f"\\nmost frequent confusion: true {i} predicted as {j} ({off[i, j]} times)")
""")

code("""
plt.figure(figsize=(7, 6))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
for a in range(10):
    for b in range(10):
        plt.text(b, a, cm[a, b], ha="center", va="center", fontsize=7,
                 color="white" if cm[a, b] > cm.max() / 2 else "black")
plt.xlabel("predicted"); plt.ylabel("true"); plt.title("Confusion matrix (test)")
plt.xticks(range(10)); plt.yticks(range(10))
plt.show()
""")

code("""
wrong = np.where(y_te != test_pred)[0]
print(f"misclassified test images: {len(wrong)} of {len(y_te)} ({len(wrong)/len(y_te):.2%})")
fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
for ax, idx in zip(axes.ravel(), wrong[:16]):
    ax.imshow(X_te[idx].reshape(28, 28), cmap="gray")
    ax.set_title(f"t{y_te[idx]} p{test_pred[idx]}", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.show()
""")
md("## 4. Hyperparameter sweeps\n\nThe sweeps in `experiments/mnist.py` change one factor at a time and train for 3 epochs with a single seed. Results are read from `summary.json`.")

code("""
for group, rows in summary["sweep"].items():
    labels = [r["label"] for r in rows]
    accs = [r["val_accuracy"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(labels, accs)
    ax.set_ylim(min(accs) - 0.01, max(accs) + 0.005)
    ax.set_title(f"Validation accuracy vs {group} (3 epochs, 1 seed)")
    ax.set_ylabel("val accuracy")
    for k, v in enumerate(accs):
        ax.text(k, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    plt.show()
""")

md("""
**Reading the sweeps**

- **Width** has the largest effect: 32 neurons clearly underfits, while 256 is best among these.
- **Depth** helps only a little at this budget. One to three layers of width 128 are within about 0.3%.
- **Learning rate**: 1e-3 works well. 1e-4 is too slow for 3 epochs.
- **Batch size**: 16 costs the most time per epoch. 64 is a good middle choice.

Caveat: these are single runs with 3 epochs. The next section checks whether differences of this size are reliable.
""")

md("## 5. Seed variance\n\nTo judge whether a 0.2% gap is real, we train the baseline with several seeds (different weight initialization and batch order) on the same data split and report mean and standard deviation.")

code("""
seeds = [0, 1, 2]
accs = []
for s in seeds:
    m = build_mlp((128, 64), seed=s)
    train_model(m, X_tr, y_tr, X_va, y_va, lr=1e-3, batch_size=64, epochs=3, seed=s)
    accs.append(evaluate_split(m, X_va, y_va)["accuracy"])
    print(f"seed {s}: val accuracy {accs[-1]:.4f}")
print(f"mean = {np.mean(accs):.4f}, std = {np.std(accs, ddof=1):.4f} over {len(seeds)} seeds")
""")

md("""
**Interpretation.** If the standard deviation across seeds is about the same size as the differences in the sweep, those differences are within run-to-run noise. Treat small gaps (below about 0.5%) as inconclusive and rely on larger effects such as width.
""")

md("## 6. Inference on new images\n\nThe saved model is used on raw 28×28 `uint8` images. `predict_new_images` returns the predicted digit and the softmax probabilities.")

code("""
rng = np.random.default_rng(7)
sample_idx = rng.choice(len(X_te), size=6, replace=False)
raw_images = (X_te[sample_idx] * 255).round().astype(np.uint8).reshape(-1, 28, 28)
classes, probs = predict_new_images(model, raw_images)

fig, axes = plt.subplots(1, 6, figsize=(12, 2.8))
for ax, img, c, p, t in zip(axes, raw_images, classes, probs, y_te[sample_idx]):
    ax.imshow(img, cmap="gray")
    ax.set_title(f"pred {c} ({p[c]:.2f})\\ntrue {t}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()
print("predicted:", classes.tolist())
print("true:     ", y_te[sample_idx].tolist())
""")

md("""
## Summary

- The from-scratch MLP reaches about 97.8% test accuracy with 10 epochs.
- Most errors are between visually similar digits (see the confusion matrix).
- Width matters more than depth at this budget. Choose learning rate and batch size with seed variance in mind.
""")


nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nb["metadata"]["language_info"] = {"name": "python"}
with open(OUT, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"wrote {OUT} with {len(cells)} cells")

