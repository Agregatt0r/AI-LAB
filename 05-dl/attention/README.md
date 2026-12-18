# Attention

Attention is a way to compute a **weighted summary of a set of vectors**, where the weights are chosen by similarity between a query and each item's key. It is the operation that replaced recurrence as the main sequence-mixing tool.

The core formula is **scaled dot-product attention**:

$$
\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V})
= \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}
$$

- $\mathbf{Q}$ (queries): what each position is looking for.
- $\mathbf{K}$ (keys): what each position offers as a match.
- $\mathbf{V}$ (values): the content that gets averaged according to the match weights.

---

## 📂 Directory Structure

```text
attention/
├── query-key-value/       # Q, K, V meaning, projections, shape tracking
├── self-attention/        # scaled dot-product attention, why sqrt(d_k), permutation invariance
└── multi-head-attention/  # parallel heads, concat, output projection
```

---

## 📊 Quick Reference

| Step | Operation | Shape ($n$ tokens, $d_k$ per head) |
|---|---|---|
| Project | $\mathbf{Q}=\mathbf{X}\mathbf{W}_Q$, $\mathbf{K}=\mathbf{X}\mathbf{W}_K$, $\mathbf{V}=\mathbf{X}\mathbf{W}_V$ | $(n, d_k)$ each |
| Score | $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top / \sqrt{d_k}$ | $(n, n)$ |
| Normalize | $\mathbf{A} = \operatorname{softmax}(\mathbf{S})$ (row-wise) | $(n, n)$ |
| Mix | $\mathbf{O} = \mathbf{A}\mathbf{V}$ | $(n, d_k)$ |

Self-attention has no order awareness — that is why Transformers add **positional encoding** (see `transformers/positional-encoding`).
