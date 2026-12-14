# Results: Custom NumPy Framework vs PyTorch on MNIST

Phase 2 final report. Numbers come from `experiments/results/comparison/comparison.json`
(produced by `python experiments/compare_implementations.py`) and from the single-run
logs in `experiments/results/mnist/summary.json` and `experiments/results/mnist_pytorch/summary.json`.

---

## 1. Setup (identical for both implementations)

| Item | Value |
|---|---|
| Data | MNIST, 50,000 train / 10,000 validation / 10,000 test, pixels scaled to [0, 1], flattened to 784 |
| Architecture | 784 → 128 → ReLU → 64 → ReLU → 10 (logits, softmax inside cross-entropy) |
| Loss | Cross-entropy |
| Optimizer | Adam, lr = 1e-3, default betas |
| Batch size / epochs | 64 / 10 |
| Seeds | 0, 1, 2 (each run in its own process) |
| Hardware | Apple Silicon. NumPy on CPU, PyTorch on MPS (GPU) |

---

## 2. Results (mean ± std over 3 seeds)

| Metric | NumPy (our framework) | PyTorch |
|---|---|---|
| Test accuracy | 0.9737 ± 0.0043 | 0.9740 ± 0.0014 |
| Test macro F1 | 0.9735 ± 0.0043 | 0.9738 ± 0.0014 |
| Test loss | 0.0977 ± 0.0164 | 0.0973 ± 0.0080 |
| Final train loss | 0.0184 ± 0.0013 | 0.0214 ± 0.0012 |
| Final validation loss | 0.1079 ± 0.0132 | 0.1049 ± 0.0029 |
| Training time, s | 7.07 ± 0.12 | 14.30 ± 0.14 |
| Inference, 10k images, ms | 11.55 ± 0.06 | 0.36 ± 0.03 |
| Peak process memory, MB | 966 ± 17 | 1503 ± 24 |
| Lines of code (model + framework) | 474 | 133 |

Plots: `experiments/results/comparison/comparison.png` (validation loss per seed, training time).

---

## 3. What the numbers mean

**Accuracy is the same.** The difference in mean test accuracy is 0.03 percentage points, far below the seed spread (0.14–0.43 pp). Our framework does not lose accuracy compared with PyTorch.

**Validation loss shows overfitting.** In the comparison plot, the validation loss of most runs reaches its minimum around epochs 4–6 and then rises, while training loss keeps falling. The final-epoch model is therefore not the best one. Early stopping (see `regularization/early-stopping`) would select an epoch near the minimum. We did not apply it, so the reported numbers are for the fixed 10-epoch budget.

**Training time favors NumPy in this setup.** The model is small (about 110k parameters), so GPU kernel launch and host-device transfer costs dominate on MPS. This is a statement about this model size, not about the frameworks in general.

**Inference compares CPU with GPU.** NumPy's 11.6 ms and PyTorch's 0.36 ms differ mainly because one runs on CPU and the other on the GPU, not because of the framework alone.

**Memory includes the dataset.** Peak process RSS contains Python, NumPy or PyTorch, and the MNIST arrays (about 600 MB in float64). It is a whole-process figure, not the model's own memory.

**Code size compares different scopes.** The NumPy count includes the framework (layers, losses, optimizers, model) and the experiment script. The PyTorch count includes only the experiment script, because `nn.Linear`, `CrossEntropyLoss`, and `Adam` come from the library. This is the trade-off: less code to write, but the internals are no longer visible.


---

## 4. Verification

- **Gradients:** on identical weights and inputs, the maximum absolute difference between our backpropagation and PyTorch autograd is 5.6e-17 (float64). Measured in `experiments/mnist_pytorch.py`.
- **Unit and gradient tests:** `pytest` runs the layer, activation, loss, optimizer, model, metric, and data tests, plus finite-difference checks on full networks. 59 tests pass.
- **Save/load:** the saved model reloads and reproduces the same test predictions.

---

## 5. Phase 2 checklist

| Requirement | Status |
|---|---|
| Own mini-framework (Linear, ReLU, Sigmoid, Softmax, Sequential, MSE/CE losses, SGD, Adam, fit/predict/evaluate) | Done (`nn/`) |
| Forward and backward propagation written by hand | Done (no autograd) |
| Mini-batch training, validation loop | Done |
| Save and load parameters | Done |
| Unit tests and gradient checks | Done (`tests/`, all passing) |
| MNIST loaded, normalized, flattened, split | Done (`experiments/mnist_data.py`) |
| Training/validation loss, accuracy, F1, confusion matrix, misclassified examples | Done (`experiments/mnist.py`, `notebooks/training_analysis.ipynb`) |
| Effect of depth, width, learning rate, batch size | Done, single seed (sweep); see limitations |
| PyTorch version of the same model | Done (`experiments/mnist_pytorch.py`) |
| Custom vs PyTorch comparison under controlled conditions | Done (`experiments/compare_implementations.py`) |
| Documentation, plots, results | Done (README, this file, notebook, plots) |
| Code in a GitHub repository | Not done: the folder is not committed or pushed |

---

## 6. Limitations

- **Three seeds** for the comparison. Differences below about 0.5 pp in accuracy cannot be resolved.
- **Hyperparameter sweeps use one seed and 3 epochs.** Their ranking is indicative only, except for width, whose effect is larger than the seed spread.
- **PyTorch on MPS is not bit-reproducible.** The same seed gave test accuracy 0.9724 in one run and 0.9759 in the comparison run. Exact numbers vary between runs.
- **No early stopping** in the comparison, so the final models are slightly past their validation-loss minimum.
- **One architecture and one dataset.** Conclusions about speed and memory apply to this small MLP on Apple hardware.
- **Test set was used for reporting only.** Architecture and hyperparameters were fixed beforehand.

---

## 7. Conclusions

1. For this task, the from-scratch framework and PyTorch reach the same accuracy (about 97.4%).
2. PyTorch's advantages here are code size and convenience. Its GPU is slower for training this small model but faster for inference.
3. The validation curve shows the model stops improving around epoch 5. The next improvement should come from early stopping or regularization, not from a larger model.
4. Any further architecture change (e.g. width 256) should be checked with several seeds first.
