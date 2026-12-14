# Neural Network from Scratch

A small NumPy-only framework for fully connected neural networks. Forward propagation, backpropagation, losses, optimizers, mini-batch training, evaluation, and save/load are all written by hand. No autograd, no PyTorch, no ready-made network or optimizer classes.

This is the Phase 2 project described in `../README.md` (section 9). The theory behind each component lives in the modules `../neural-network-basics`, `../activation-functions`, `../loss-functions`, `../forward-propagation`, `../derivatives-and-gradients`, `../backpropagation`, `../optimizers`, and `../regularization`.

---

## 📂 Structure

```
neural-network-from-scratch/
├── nn/
│   ├── layers.py         # Linear(in_features, out_features): forward, backward, dW/db
│   ├── activations.py    # ReLU, Sigmoid, Tanh, Softmax with backward
│   ├── losses.py         # MSELoss, BCELoss, CrossEntropyLoss (softmax fused)
│   ├── optimizers.py     # SGD (with momentum), Adam
│   ├── initializers.py   # Xavier/Glorot uniform, He normal
│   ├── models.py         # Sequential: fit, predict, predict_classes, evaluate, save, load
│   └── utils.py          # one_hot, train/test split, standardize, finite differences, plots
├── tests/
│   ├── test_layers.py
│   ├── test_activations.py
│   ├── test_losses.py
│   ├── test_gradients.py     # End-to-end backprop vs finite differences
│   ├── test_optimizers.py
│   └── test_models.py        # fit/predict/evaluate/save/load
├── experiments/
│   ├── xor.py            # Trains on XOR with SGD+momentum and Adam, saves loss plots
│   ├── mnist_data.py     # Downloads MNIST (IDX), parses it, scales to [0,1], flattens to 784
│   └── mnist.py          # Main MNIST experiment: training, metrics, plots, sweeps, save/load
├── notebooks/
│   ├── build_notebook.py       # Generates training_analysis.ipynb with nbformat
│   └── training_analysis.ipynb # Executed analysis of the MNIST run (outputs stored)
├── models/
│   └── mnist_mlp.npz     # Saved trained MNIST model (created by experiments/mnist.py)
├── pyproject.toml
└── README.md
```

---

## 🚀 Quick Start

```bash
cd 03-nn/neural-network-from-scratch
pip install -e ".[dev]"        # or: pip install numpy matplotlib pytest scikit-learn nbformat nbclient
pytest                         # unit, gradient, data and metric tests
python experiments/xor.py      # XOR with SGD+momentum and Adam, plots in experiments/results/
python experiments/mnist.py    # MNIST: 10 epochs, metrics, plots, saves models/mnist_mlp.npz
python experiments/mnist.py --sweep   # also runs layer/width/lr/batch sweeps (about 1 min)
```

The first MNIST run downloads about 11 MB into `data/mnist/`.

### Notebook

```bash
python notebooks/build_notebook.py                       # regenerate the .ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/training_analysis.ipynb
```

Open `notebooks/training_analysis.ipynb` in VS Code or Jupyter to read the analysis.
It requires `experiments/results/mnist/summary.json`, so run `mnist.py --sweep` first.

## 📊 MNIST Results

| Model | Validation accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|
| MLP 784-128-64-10, Adam lr=1e-3, batch 64, 10 epochs | 97.65% | 97.79% | 0.978 |

Seed variance (3 seeds, 3 epochs, validation accuracy): mean 96.80%, std 0.18%. Differences below about 0.5% in the sweeps are within this noise. See the notebook for details.

Example:

```python
import numpy as np
from nn import Linear, Tanh, Sigmoid, Sequential, BCELoss, Adam

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

model = Sequential(Linear(2, 8, init="xavier", seed=0), Tanh(),
                   Linear(8, 1, init="xavier", seed=1), Sigmoid())
model.fit(X, y, BCELoss(), Adam(lr=0.05), epochs=2000)
print(model.predict_classes(X))   # [0 1 1 0]
```

---

## 🧮 Mathematical Operations

| Component | Forward | Backward (given $G = \partial L / \partial \text{output}$) |
|---|---|---|
| `Linear` | $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$ | $\partial\mathbf{W} = \mathbf{X}^\top G$, $\partial\mathbf{b} = \sum_\text{rows} G$, $\partial\mathbf{X} = G\mathbf{W}^\top$ |
| `ReLU` | $\max(0, x)$ | $G \odot \mathbb{1}[x > 0]$ |
| `Sigmoid` | $\sigma(x)$ | $G \odot \sigma(x)(1-\sigma(x))$ |
| `Tanh` | $\tanh(x)$ | $G \odot (1 - \tanh^2 x)$ |
| `Softmax` | $s_k = e^{x_k}/\sum_j e^{x_j}$ | $s \odot (G - \sum_j G_j s_j)$ per row |
| `MSELoss` | $\frac{1}{n}\sum(p - y)^2$ | $\frac{2}{n}(p - y)$ |
| `BCELoss` | $-\frac{1}{n}\sum[y\log p + (1-y)\log(1-p)]$ | $\frac{p - y}{p(1-p)}\cdot\frac{1}{n}$ |
| `CrossEntropyLoss` (logits) | $-\frac{1}{n}\sum\log \text{softmax}(z)_{y}$ | $\frac{\text{softmax}(z) - \text{onehot}(y)}{n}$ |

Optimizers (in place, per parameter $\theta$, gradient $g$):

- **SGD**: $v \leftarrow \mu v + g$, $\theta \leftarrow \theta - \eta v$ (plain SGD when $\mu = 0$).
- **Adam**: $m \leftarrow \beta_1 m + (1-\beta_1)g$, $v \leftarrow \beta_2 v + (1-\beta_2)g^2$, $\theta \leftarrow \theta - \eta \frac{m/(1-\beta_1^t)}{\sqrt{v/(1-\beta_2^t)} + \epsilon}$.

---

## ✅ Verification

- **Gradient checks**: `tests/test_gradients.py` compares backprop through full networks with central finite differences for every parameter. Layer- and activation-level checks live in `test_layers.py` and `test_activations.py`.
- **Input validation**: wrong shapes, invalid labels, and invalid hyperparameters raise `ValueError` with a message.
- **Save/load**: parameters are stored with `np.savez`; loading checks the number of arrays and every shape.

---

## 📝 Design Notes

- Layers expose `forward`, `backward`, `parameters()`, and `gradients()`. `Sequential` calls them in order and passes the flat list of parameters to the optimizer, which updates them in place.
- The loss is separate from the network. `loss.backward()` returns $\partial L / \partial \text{pred}$, which starts the backward pass.
- `CrossEntropyLoss` fuses softmax with the loss for stability. Use `Softmax()` as a layer only when you need probabilities inside the network (e.g. with `MSELoss`).
- Training is mini-batch by default when `batch_size` is set. `batch_size=None` gives full-batch gradient descent.

---

## ⚠️ Limitations

- Only fully connected layers are supported; no convolution, recurrence, or dropout/batch-norm layers yet.
- Parameters are updated in place, so a model cannot be shared across threads without care.
- The save format stores weights only; the architecture must be rebuilt by the caller before `load()`.
