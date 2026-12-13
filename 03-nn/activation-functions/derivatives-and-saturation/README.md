# Derivatives, Saturation, and Vanishing Gradients

Backpropagation multiplies local derivatives of activations along the path from loss to each weight. The size of those derivatives decides whether gradients stay useful.

---

## 1. Local Derivatives

| Activation | $f(z)$ | $f'(z)$ | $\max f'(z)$ |
|---|---|---|---|
| Sigmoid | $\sigma(z)$ | $\sigma(z)(1-\sigma(z))$ | $0.25$ |
| Tanh | $\tanh(z)$ | $1-\tanh^2(z)$ | $1.0$ |
| ReLU | $\max(0,z)$ | $\mathbb{1}[z>0]$ | $1.0$ |
| Leaky ReLU | $\max(\alpha z, z)$ | $1$ or $\alpha$ | $1.0$ |

---

## 2. Saturation

A function **saturates** when its output stops changing for large $|z|$, so its derivative approaches 0. Sigmoid and tanh saturate on both sides; ReLU saturates only on the negative side (and that is the dead-unit case).

---

## 3. Vanishing Gradients

For a chain of $L$ layers, the gradient reaching the first layer contains a product of local derivatives:

$$\frac{\partial L}{\partial \mathbf{w}^{(1)}} \propto \prod_{l=2}^{L} f'(z^{(l)}) \cdot \mathbf{W}^{(l)}$$

If each factor is about $0.25$ (sigmoid's maximum), then after 10 layers the gradient is scaled by about $0.25^{10} \approx 10^{-6}$. Early layers barely learn.

---

## 4. Exploding Gradients

If the factors are consistently larger than 1 (large weights, or derivatives of 1 combined with large weight matrices), the product grows exponentially. Gradient clipping is the usual remedy (see `optimizers/initialization`).

---

## 5. What the Plots Show

Run `practice.py` to generate `activation_functions.png`, with the functions and their derivatives side by side. The plot makes saturation visible: flat regions where the derivative is near zero.
