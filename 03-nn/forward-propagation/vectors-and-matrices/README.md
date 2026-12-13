# Vectors and Matrices in Neural Networks

Neural networks operate on tensors. Understanding the shapes of these objects is the first step to implementing any network correctly.

- **Single example**: a feature vector $\mathbf{x} \in \mathbb{R}^{d}$.
- **Batch**: a matrix $\mathbf{X} \in \mathbb{R}^{N \times d}$, one example per row.
- **Weight matrix** of a layer: $\mathbf{W} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$.

---

## 1. Matrix Multiplication

For $\mathbf{X} \in \mathbb{R}^{N \times d_{\text{in}}}$ and $\mathbf{W} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$:

$$(\mathbf{X}\mathbf{W})_{ij} = \sum_{k=1}^{d_{\text{in}}} X_{ik} W_{kj}, \qquad \mathbf{X}\mathbf{W} \in \mathbb{R}^{N \times d_{\text{out}}}$$

The inner dimensions must match: $(N, d_{\text{in}}) \cdot (d_{\text{in}}, d_{\text{out}})$. Each output entry is a dot product of one row of $\mathbf{X}$ with one column of $\mathbf{W}$, that is, one neuron's weighted sum for one example.

---

## 2. Manual Example

$$\mathbf{X} = \begin{pmatrix}1 & 2\\ 3 & 4\end{pmatrix}, \qquad \mathbf{W} = \begin{pmatrix}0.5 & -1\\ 1 & 0\end{pmatrix}$$

$$\mathbf{X}\mathbf{W} = \begin{pmatrix}1\cdot0.5 + 2\cdot1 & 1\cdot(-1) + 2\cdot0\\ 3\cdot0.5 + 4\cdot1 & 3\cdot(-1) + 4\cdot0\end{pmatrix} = \begin{pmatrix}2.5 & -1\\ 5.5 & -3\end{pmatrix}$$

---

## 3. Shape Rules

| Operation | Shapes | Result |
|---|---|---|
| $\mathbf{X}\mathbf{W}$ | $(N, d_{\text{in}})\cdot(d_{\text{in}}, d_{\text{out}})$ | $(N, d_{\text{out}})$ |
| $\mathbf{X} + \mathbf{b}$ | $(N, d_{\text{out}}) + (d_{\text{out}},)$ | $(N, d_{\text{out}})$ (broadcast) |
| Elementwise $f(\mathbf{Z})$ | $(N, d_{\text{out}})$ | $(N, d_{\text{out}})$ |

Matrix multiplication is **not commutative**: $\mathbf{X}\mathbf{W}$ and $\mathbf{W}\mathbf{X}$ are generally different (and often undefined).
