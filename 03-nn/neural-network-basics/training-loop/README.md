# Training Loop: Prediction → Loss → Gradients → Updates

Training a neural network means finding parameters $\theta$ (weights and biases) that make predictions close to the targets. Every training method follows the same loop:

```
1. Prediction:  ŷ = f(x; θ)                 forward pass
2. Loss:        L = ℓ(ŷ, y)                 how wrong is the prediction?
3. Gradients:   ∂L/∂θ                       how does each parameter affect the loss?
4. Update:      θ ← θ − η · ∂L/∂θ           move parameters to reduce the loss
```

- $\eta$ is the **learning rate**: the size of each step.
- The gradient points in the direction of **increasing** loss, so we subtract it.

---

## 1. Single-Neuron Example

Model: $\hat{y} = wx + b$ (linear, no activation for simplicity). Loss: $L = (\hat{y} - y)^2$.

Data: $x = 2$, $y = 3$. Start with $w = 0.5$, $b = 0$, $\eta = 0.05$.

**Step 1 — Prediction**: $\hat{y} = 0.5 \cdot 2 + 0 = 1.0$

**Step 2 — Loss**: $L = (1.0 - 3)^2 = 4.0$

**Step 3 — Gradients** (chain rule):

$$\frac{\partial L}{\partial \hat{y}} = 2(\hat{y} - y) = -4, \qquad \frac{\partial L}{\partial w} = \frac{\partial L}{\partial \hat{y}} \cdot x = -8, \qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial \hat{y}} = -4$$

**Step 4 — Update**:

$$w \leftarrow 0.5 - 0.05(-8) = 0.9, \qquad b \leftarrow 0 - 0.05(-4) = 0.2$$

New prediction: $\hat{y} = 0.9 \cdot 2 + 0.2 = 2.0$, new loss $L = 1.0$. The loss dropped from 4 to 1.

---

## 2. Epochs and Iterations

- **Iteration**: one forward/backward pass and one parameter update.
- **Epoch**: one full pass over the training dataset.
- With mini-batches of size $B$ and $N$ examples, one epoch has $\lceil N / B \rceil$ iterations.

---

## 3. Why the Loop Works

Each update reduces the loss locally because it moves parameters against the gradient (see `derivatives-and-gradients`). Backpropagation (see `backpropagation`) is the efficient way to compute all gradients in a deep network.
