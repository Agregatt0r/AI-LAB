# Self-Attention

**Self-attention** is attention where the queries, keys, and values all come from the **same sequence**. Every token looks at every other token (including itself), so the representation of each token is updated with context from the whole sequence:

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q,\quad
\mathbf{K} = \mathbf{X}\mathbf{W}_K,\quad
\mathbf{V} = \mathbf{X}\mathbf{W}_V
$$

$$
\operatorname{SelfAttention}(\mathbf{X}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}
$$

Here $\mathbf{X} \in \mathbb{R}^{n \times d_{model}}$ has one row per token and $d_k = d_{model}$ for a single head.

---

## 🧮 Scaled Dot-Product, Step by Step

1. **Scores** $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top$: entry $(i,j)$ is how much token $i$ attends to token $j$.
2. **Scale** by $1/\sqrt{d_k}$.
3. **Softmax** each row: the attention weights $\mathbf{A}_{ij}$ sum to 1 over $j$.
4. **Mix values**: $\mathbf{O} = \mathbf{A}\mathbf{V}$; row $i$ is a weighted average of all value vectors from token $i$'s point of view.

---

## 📏 Why Divide by $\sqrt{d_k}$?

If the components of $\mathbf{q}$ and $\mathbf{k}$ are roughly independent with mean 0 and variance 1, then

$$
\operatorname{Var}\!\left(\mathbf{q}\cdot\mathbf{k}\right) = d_k
$$

Large $d_k$ makes dot products large in magnitude, so softmax saturates (one weight $\approx 1$, the rest $\approx 0$) and gradients become tiny. Dividing by $\sqrt{d_k}$ restores unit variance and keeps the distribution of weights soft.

---

## 🔄 Properties

- **Permutation equivariance**: if you reorder the input tokens, the outputs are reordered the same way and otherwise identical. Self-attention by itself does not know position — positional encoding must be added (`transformers/positional-encoding`).
- **Long-range dependency in one step**: any token can attend directly to any other token, avoiding the chain of recurrence that plagues RNNs.
- **Cost**: the score matrix is $n \times n$, so time and memory grow as $O(n^2 d)$.

---

## 🎭 Causal Masking (used in decoders)

In a decoder, token $i$ must not see tokens $j > i$. Setting those scores to $-\infty$ before softmax makes their weights exactly 0:

$$
\mathbf{S}_{ij} = -\infty \quad \text{for } j > i
$$

Masked attention is covered in `transformers/attention`.

---

## 📂 Practice

`practice.py` (NumPy, cross-checked with `torch.nn.functional.scaled_dot_product_attention`):

1. Implements scaled dot-product self-attention from scratch.
2. Verifies the output against PyTorch's `scaled_dot_product_attention`.
3. Shows the effect of the $1/\sqrt{d_k}$ scaling on the softmax (weights sharpen without it as $d_k$ grows).
4. Checks permutation equivariance: reordering tokens reorders the outputs identically.

```bash
python practice.py
```
