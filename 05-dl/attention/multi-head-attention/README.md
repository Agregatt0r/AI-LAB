# Multi-Head Attention

One attention pattern is not enough: different tokens may need to attend for different reasons (syntax, coreference, local context). **Multi-head attention** runs several attention computations ("heads") in parallel in different learned subspaces and combines their outputs.

$$
\operatorname{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V})
= \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\,\mathbf{W}_O
$$

$$
\text{head}_i = \operatorname{Attention}\!\left(\mathbf{X}\mathbf{W}_Q^{(i)},\, \mathbf{X}\mathbf{W}_K^{(i)},\, \mathbf{X}\mathbf{W}_V^{(i)}\right)
$$

Each head projects to a smaller dimension $d_k = d_{model} / h$. Because every head is smaller, the total cost is comparable to a single full-width head.

---

## 📐 Shapes

Example from the original Transformer: $d_{model} = 512$, $h = 8$, so $d_k = d_v = 64$ per head.

| Tensor | Shape |
|---|---|
| Input $\mathbf{X}$ | $(n, d_{model})$ |
| Per-head $\mathbf{Q}_i, \mathbf{K}_i, \mathbf{V}_i$ | $(n, d_k)$ with $d_k = d_{model}/h$ |
| Per-head scores $\mathbf{Q}_i\mathbf{K}_i^\top / \sqrt{d_k}$ | $(n, n)$ |
| Per-head output | $(n, d_k)$ |
| Concatenated heads | $(n, h \cdot d_k) = (n, d_{model})$ |
| Final output (after $\mathbf{W}_O$) | $(n, d_{model})$ |

---

## 🧠 Why Multiple Heads?

- Each head has its own $\mathbf{W}_Q^{(i)}, \mathbf{W}_K^{(i)}, \mathbf{W}_V^{(i)}$, so it learns a different similarity measure and a different way to mix values.
- Heads can specialize: some track nearby tokens, others long-range relationships.
- Concatenation followed by $\mathbf{W}_O$ lets the model combine the heads' findings into one vector per token.

---

## 🔢 Parameters

For $h$ heads with $d_k = d_{model}/h$: each head has three $d_{model} \times d_k$ matrices, so the Q/K/V projections together cost $3\,d_{model}^2$ — the same as a single full-width head. The output projection $\mathbf{W}_O$ adds another $d_{model} \times d_{model}$.

---

## 📂 Practice

`practice.py` (NumPy, cross-checked with PyTorch):

1. Splits the input across heads and computes attention per head.
2. Concatenates heads and applies the output projection.
3. Verifies the result against PyTorch's per-head scaled dot-product attention.
4. Prints per-head attention weights to show that heads can differ.

```bash
python practice.py
```
