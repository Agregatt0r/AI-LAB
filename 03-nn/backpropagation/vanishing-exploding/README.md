# Vanishing and Exploding Gradients

In backpropagation, the gradient reaching an early layer is a **product** of many local Jacobians. If those factors are consistently smaller than 1, the gradient vanishes. If they are consistently larger than 1, it explodes.

---

## 1. Why a Product?

For a chain $L$ layers deep, the backward recipe multiplies one factor per layer:

$$\frac{\partial L}{\partial \mathbf{A}^{(1)}} = \frac{\partial L}{\partial \mathbf{A}^{(L)}} \prod_{l=2}^{L} \Big(\mathbf{W}^{(l)\top} \cdot \operatorname{diag}\big(f'(\mathbf{Z}^{(l)})\big)\Big)$$

Each factor combines the weight matrix and the activation derivative.

---

## 2. Vanishing Gradients

If $|f'| \le 0.25$ (sigmoid) and weights are small, every layer shrinks the gradient. After 10 sigmoid layers the factor is about $0.25^{10} \approx 10^{-6}$. Early layers barely change, so they cannot learn.

Causes:
- Saturating activations (sigmoid, tanh).
- Too-small weight initialization.

Remedies: ReLU, He/Xavier initialization, residual connections, normalization.

---

## 3. Exploding Gradients

If the layer factors are consistently larger than 1 (large weights, or derivatives above 1), the gradient grows exponentially with depth. Updates become huge, and the loss may become `NaN`.

Remedies:
- **Gradient clipping**: rescale the gradient if its norm exceeds a threshold $c$: $\mathbf{g} \leftarrow \mathbf{g}\cdot\min\!\big(1, \tfrac{c}{\lVert \mathbf{g}\rVert}\big)$.
- Careful initialization and learning rate.

---

## 4. Practical Check

Monitor the gradient norm of each layer during training. Healthy training shows similar magnitudes across layers. Diverging norms across depth indicate vanishing or exploding gradients.
