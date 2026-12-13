# Backpropagation for a Dense (Linear) Layer

A dense layer computes $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$ for a batch $\mathbf{X} \in \mathbb{R}^{N \times d_{\text{in}}}$. Given the upstream gradient $\mathbf{G} = \frac{\partial L}{\partial \mathbf{Z}} \in \mathbb{R}^{N \times d_{\text{out}}}$, we need three results:

---

## 1. Gradient w.r.t. Weights

Each entry $W_{kj}$ affects $Z_{ij} = \sum_k X_{ik} W_{kj} + b_j$ for every example $i$. Summing over the batch:

$$\frac{\partial L}{\partial W_{kj}} = \sum_i X_{ik}\, G_{ij} \quad\Longrightarrow\quad \frac{\partial L}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}$$

Shapes: $(d_{\text{in}}, N)\cdot(N, d_{\text{out}}) = (d_{\text{in}}, d_{\text{out}})$.

---

## 2. Gradient w.r.t. Bias

$b_j$ is added to every row, so its gradient sums over the batch:

$$\frac{\partial L}{\partial b_j} = \sum_i G_{ij} \quad\Longrightarrow\quad \frac{\partial L}{\partial \mathbf{b}} = \sum_{\text{rows}} \mathbf{G}$$

---

## 3. Gradient w.r.t. Input (passed to the previous layer)

$$\frac{\partial L}{\partial X_{ik}} = \sum_j G_{ij} W_{kj} \quad\Longrightarrow\quad \frac{\partial L}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top$$

Shapes: $(N, d_{\text{out}})\cdot(d_{\text{out}}, d_{\text{in}}) = (N, d_{\text{in}})$.

---

## 4. Batch Averaging

If the loss is a mean over $N$ examples, the factor $\frac{1}{N}$ is already contained in $\mathbf{G}$. The layer itself does not divide again.

---

## 5. Manual Example

$\mathbf{X} = \begin{pmatrix}1 & 2\end{pmatrix}$, $\mathbf{W} = \begin{pmatrix}0.5 & 1\\ -1 & 0\end{pmatrix}$, $\mathbf{b} = (0.5, -0.5)$, upstream $\mathbf{G} = (1, 2)$:

- $\frac{\partial L}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G} = \begin{pmatrix}1\\2\end{pmatrix}\begin{pmatrix}1 & 2\end{pmatrix} = \begin{pmatrix}1 & 2\\ 2 & 4\end{pmatrix}$
- $\frac{\partial L}{\partial \mathbf{b}} = (1, 2)$
- $\frac{\partial L}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top = (1, 2)\begin{pmatrix}0.5 & -1\\ 1 & 0\end{pmatrix} = (2.5,\ -1)$
