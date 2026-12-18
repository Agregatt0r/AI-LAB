# Residual Connections

Every Transformer sublayer (attention, FFN) is wrapped in a **residual connection**:

$$
\mathbf{y} = \mathbf{x} + \operatorname{Sublayer}(\mathbf{x})
$$

The sublayer only has to learn a **correction** to the input rather than a full mapping from scratch. This is the same idea as ResNet in `04-cnn/architectures`, used for the same two reasons:

1. **Identity default**: if the best thing for a sublayer is to do nothing, it can push its output toward 0 and the block becomes the identity.
2. **Gradient highway**: for $\mathbf{y} = \mathbf{x} + f(\mathbf{x})$,

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \mathbf{I} + \frac{\partial f}{\partial \mathbf{x}}
$$

so the gradient has a direct path to earlier layers even if $\partial f/\partial \mathbf{x}$ is small.

---

## 🧱 Placement: Pre-Norm vs Post-Norm

- **Post-norm** (original Transformer): $\mathbf{y} = \operatorname{LayerNorm}(\mathbf{x} + \operatorname{Sublayer}(\mathbf{x}))$. Normalization sits on the residual path.
- **Pre-norm** (common in modern implementations): $\mathbf{y} = \mathbf{x} + \operatorname{Sublayer}(\operatorname{LayerNorm}(\mathbf{x}))$. The identity path stays pure, which trains more stably for deep stacks.

Dropout is usually applied to the sublayer output before the addition: $\mathbf{x} + \operatorname{Dropout}(\operatorname{Sublayer}(\mathbf{x}))$.

---

## 📐 Shapes

The addition requires the sublayer output to have the same shape as its input: $(n, d_{model})$ for all Transformer sublayers. When dimensions differ, a projection is needed (a linear layer, as in a ResNet projection shortcut).

---

## 📂 Practice

`practice.py` (NumPy + PyTorch autograd):

1. Implements a residual add and verifies it against PyTorch.
2. Shows the gradient identity term: with a zero sublayer, $\partial \mathbf{y}/\partial \mathbf{x} = \mathbf{I}$.
3. Compares gradient magnitude through a deep stack with and without residual connections (without them the gradient shrinks with depth).

```bash
python practice.py
```
