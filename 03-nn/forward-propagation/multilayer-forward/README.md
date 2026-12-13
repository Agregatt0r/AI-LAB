# Multilayer Forward Pass

A multilayer network is a sequence of dense layers, each followed by an activation. The output of one layer becomes the input of the next:

$$\mathbf{A}^{(0)} = \mathbf{X}, \qquad \mathbf{Z}^{(l)} = \mathbf{A}^{(l-1)}\mathbf{W}^{(l)} + \mathbf{b}^{(l)}, \qquad \mathbf{A}^{(l)} = f^{(l)}\left(\mathbf{Z}^{(l)}\right)$$

The final output is $\hat{\mathbf{Y}} = \mathbf{A}^{(L)}$.

---

## 1. Layer Sizes Define Shapes

For layer sizes $[d_0, d_1, \dots, d_L]$:

| Tensor | Shape |
|---|---|
| $\mathbf{X}$ | $(N, d_0)$ |
| $\mathbf{W}^{(l)}$ | $(d_{l-1}, d_l)$ |
| $\mathbf{b}^{(l)}$ | $(d_l,)$ |
| $\mathbf{Z}^{(l)}, \mathbf{A}^{(l)}$ | $(N, d_l)$ |

Example: sizes $[784, 128, 10]$ (MNIST-style): $\mathbf{W}^{(1)}$ is $(784, 128)$, $\mathbf{W}^{(2)}$ is $(128, 10)$, and the output is $(N, 10)$.

---

## 2. Effect of Layer Sizes

- Wider layers increase the number of parameters: $d_{l-1} \cdot d_l$ weights per layer.
- The output shape is determined only by the last layer's width, regardless of hidden sizes.
- A mismatch between $d_l$ of one layer and $d_{l-1}$ of the next makes the forward pass impossible, which is the most common shape bug.

---

## 3. Parameter Count Example

Sizes $[784, 128, 10]$:

$$(784 \cdot 128 + 128) + (128 \cdot 10 + 10) = 100\,480 + 1\,290 = 101\,770$$
