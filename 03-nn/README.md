# 03-nn: Neural Networks from First Principles

Neural networks are the core building block of modern Deep Learning. Every architecture, from simple multilayer perceptrons to Transformers and Vision Models, is built from the same operations: weighted sums, nonlinear activations, loss functions, and gradient-based parameter updates.

This directory contains theory notes and NumPy-only practice exercises covering how a neural network is built, trained, and regularized. It builds on `01-math` (vectors, matrices, calculus, probability) and `02-ml` (ML basics, gradient descent, loss functions).

Each topic folder contains `README.md` (theory) and `practice.py` (NumPy implementation, runnable with `python practice.py`).

---

## 🗺️ Roadmap & Modules

| # | Module | Core Focus | Why it matters in Deep Learning |
|---|---|---|---|
| 1 | **[Neural Network Basics](neural-network-basics/README.md)** | Neuron, weights, bias, layers, training loop | The atomic computation $z = \mathbf{w}^\top \mathbf{x} + b$ and how stacked neurons form a network. |
| 2 | **[Activation Functions](activation-functions/README.md)** | Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax | Nonlinearity gives networks their expressive power; derivatives control gradient flow. |
| 3 | **[Loss Functions](loss-functions/README.md)** | MSE, Binary & Categorical Cross-Entropy, logits | The loss defines what "wrong" means and drives every parameter update. |
| 4 | **[Forward Propagation](forward-propagation/README.md)** | Dense layers, batches, shapes | $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$, $\mathbf{A} = f(\mathbf{Z})$ is executed for every prediction. |
| 5 | **[Derivatives & Gradients](derivatives-and-gradients/README.md)** | Derivatives, partial derivatives, chain rule, finite differences | Gradients tell us how each parameter affects the loss. |
| 6 | **[Backpropagation](backpropagation/README.md)** | Error propagation from output to input | Computes all gradients of a network efficiently. |
| 7 | **[Optimizers](optimizers/README.md)** | SGD, Momentum, RMSProp, Adam, schedules, initialization | Determines how fast and how stably the network learns. |
| 8 | **[Regularization & Stability](regularization/README.md)** | Overfitting, L2, Dropout, Batch Norm, early stopping | Determines whether the network generalizes beyond its training data. |

---

## 📂 Directory Structure

```
03-nn/
├── neural-network-basics/        # Neuron, layers, nonlinearity, training loop
├── activation-functions/         # Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax, derivatives
├── loss-functions/               # MSE, Cross-Entropy, logits vs probabilities
├── forward-propagation/          # Z = XW + b, batches, shape tracing
├── derivatives-and-gradients/    # Derivatives, partial derivatives, chain rule
├── backpropagation/              # Gradients of neurons, layers, full networks
├── optimizers/                   # Gradient descent variants, Adam, initialization
└── regularization/               # L1/L2, Dropout, Batch Norm, early stopping
```

Each module has submodules with their own `README.md` and `practice.py`. See each module's README for the full list.

---

## 🔗 How the Pieces Connect

```mermaid
flowchart LR
    X["Input x"] --> F["Forward pass: Z = XW + b, A = f(Z)"]
    F --> L["Loss L(ŷ, y)"]
    L --> B["Backpropagation: ∂L/∂W, ∂L/∂b"]
    B --> U["Optimizer: θ ← θ − η ∇L"]
    U --> F
```

---

## 🧰 Requirements

- Python 3.x
- `numpy` (root `requirements.txt`)
- `matplotlib` (plots in `activation-functions`)

```bash
pip install -r requirements.txt matplotlib
```
