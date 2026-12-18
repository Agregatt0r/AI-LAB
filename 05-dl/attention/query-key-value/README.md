# Query, Key, Value

Attention is easiest to understand as a **soft dictionary lookup**. A normal dictionary matches an exact query to one key and returns its value. Attention compares a query to every key, turns the similarities into weights, and returns a weighted mixture of all values.

| Role | Symbol | Intuition |
|---|---|---|
| Query | $\mathbf{q}$ | What the current token is looking for |
| Key | $\mathbf{k}_j$ | The "label" or content signature of token $j$ |
| Value | $\mathbf{v}_j$ | The information token $j$ contributes if selected |

In a neural network $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ are not hand-crafted: they are **learned linear projections** of the input:

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \qquad
\mathbf{K} = \mathbf{X}\mathbf{W}_K, \qquad
\mathbf{V} = \mathbf{X}\mathbf{W}_V
$$

---

## 🔎 The Lookup Procedure

For one query $\mathbf{q}$ and $n$ keys/values:

1. **Score**: compare with every key using a dot product, $s_j = \mathbf{q}\cdot\mathbf{k}_j$.
2. **Normalize**: $\alpha_j = \dfrac{e^{s_j / \sqrt{d_k}}}{\sum_i e^{s_i / \sqrt{d_k}}}$.
3. **Combine**: $\mathbf{o} = \sum_j \alpha_j \mathbf{v}_j$.

Writing it for all $m$ queries at once gives the matrix form
$\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$.

---

## 📐 Shape Tracking

With input $\mathbf{X} \in \mathbb{R}^{n \times d_{model}}$ and projections of size $d_k$, $d_v$:

| Tensor | Shape |
|---|---|
| $\mathbf{Q} = \mathbf{X}\mathbf{W}_Q$ | $(n, d_k)$ |
| $\mathbf{K} = \mathbf{X}\mathbf{W}_K$ | $(n, d_k)$ |
| $\mathbf{V} = \mathbf{X}\mathbf{W}_V$ | $(n, d_v)$ |
| scores $\mathbf{Q}\mathbf{K}^\top$ | $(n, n)$ |
| weights after softmax | $(n, n)$, each row sums to 1 |
| output $\mathbf{A}\mathbf{V}$ | $(n, d_v)$ |

---

## 📂 Practice

`practice.py` (NumPy):

1. Builds a toy retrieval example: keys match two queries differently and the output is a weighted blend of the values.
2. Computes scores, softmax weights, and the weighted sum.
3. Checks that every output is a convex combination of the value vectors (weights non-negative and sum to 1).
4. Shows how changing the query changes which value dominates the output.

```bash
python practice.py
```
