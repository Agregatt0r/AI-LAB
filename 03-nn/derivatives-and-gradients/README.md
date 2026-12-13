# Derivatives and Gradients

Training a neural network means adjusting parameters to reduce the loss. To know *which direction* to adjust each parameter, we need derivatives: they measure how the output changes when an input changes.

---

## 📂 Directory Structure

```
derivatives-and-gradients/
├── derivatives           # Slope, rate of change, finite differences
├── partial-derivatives   # Functions of several variables, gradient vector
├── chain-rule            # Derivatives of composed functions
└── neuron-gradients      # dL/dw and dL/db for one neuron
```

---

## 🗺️ Why This Matters for Training

| Concept | Role in neural networks |
|---|---|
| Derivative $f'(x)$ | How sensitive the loss is to one scalar parameter |
| Partial derivative $\partial L / \partial w_i$ | Sensitivity to one weight among many |
| Gradient $\nabla_\theta L$ | Vector of all sensitivities; points uphill |
| Chain rule | Splits a complicated derivative into local pieces |
| Gradient descent | $\theta \leftarrow \theta - \eta \nabla_\theta L$: step downhill |

The gradient points in the direction of **steepest increase** of the loss. Subtracting it moves the parameters toward lower loss.

---

## ✅ Gradient Checking

Analytical gradients are derived by hand or by the backprop algorithm. To verify them, use **central finite differences**:

$$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}$$

This is accurate to $O(h^2)$ and is used in `backpropagation/gradient-checking`.
