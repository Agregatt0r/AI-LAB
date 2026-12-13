# Activation Functions

An **activation function** $f$ is a nonlinear function applied to the weighted sum of a neuron:

$$a = f(z), \qquad z = \mathbf{w}^\top \mathbf{x} + b$$

Without activations, stacked layers collapse into one linear map (see `neural-network-basics/nonlinearity`). The choice of activation also controls **gradient flow**: a derivative close to zero stops learning, and a derivative stuck at one value can slow it down.

This folder covers the main activation functions, their derivatives, and how they behave during training.

Each subfolder has:
- `README.md` — formulas, derivatives, intuition
- `practice.py` — NumPy implementations and experiments

---

## 🗺️ Roadmap & Modules

| # | Submodule | Core Focus | Why it matters in ML |
|---|---|---|---|
| 1 | **[Sigmoid & Tanh](sigmoid-tanh/README.md)** | S-shaped, saturating functions | Historically used; still used for gates (LSTM) and bounded outputs. |
| 2 | **[ReLU Family](relu-family/README.md)** | ReLU, Leaky ReLU, dead ReLU problem | Default choice for hidden layers in modern networks. |
| 3 | **[Softmax](softmax/README.md)** | Turning scores into a probability distribution | Standard output for multiclass classification. |
| 4 | **[Derivatives & Saturation](derivatives-and-saturation/README.md)** | $f'(z)$, saturation, vanishing gradients, plots | Derivatives are what backpropagation multiplies through layers. |
| 5 | **[Choosing an Activation](choosing-activation/README.md)** | Rules of thumb per layer and task | Practical guidance for designing networks. |

---

## 📂 Directory Structure

```
activation-functions/
├── sigmoid-tanh                  # σ(z), tanh(z), comparison on the same inputs
├── relu-family                   # ReLU, Leaky ReLU, dead ReLU
├── softmax                       # Numerically stable softmax, class probabilities
├── derivatives-and-saturation    # Derivatives, vanishing gradients, matplotlib plots
└── choosing-activation           # Hidden vs output layer choices
```

---

## 📊 Quick Reference

| Function | Formula | Output range | Derivative | Typical use |
|---|---|---|---|---|
| Sigmoid | $\sigma(z) = \frac{1}{1+e^{-z}}$ | $(0, 1)$ | $\sigma(z)(1-\sigma(z))$ | Binary output, gates |
| Tanh | $\tanh(z)$ | $(-1, 1)$ | $1-\tanh^2(z)$ | Zero-centered hidden layers (older nets) |
| ReLU | $\max(0, z)$ | $[0, \infty)$ | $1$ if $z>0$, else $0$ | Hidden layers |
| Leaky ReLU | $\max(\alpha z, z)$ | $\mathbb{R}$ | $1$ if $z>0$, else $\alpha$ | Hidden layers (avoids dead units) |
| Softmax | $\frac{e^{z_k}}{\sum_j e^{z_j}}$ | $(0,1)$, sums to 1 | Jacobian (see softmax) | Multiclass output |
