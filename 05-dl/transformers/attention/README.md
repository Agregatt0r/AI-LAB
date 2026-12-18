# Attention in the Transformer

The Attention module introduced scaled dot-product attention. Inside a Transformer it has two specific roles:

| Where | Queries come from | Keys / Values come from | Mask |
|---|---|---|---|
| **Encoder self-attention** | encoder tokens | encoder tokens | none (bidirectional) |
| **Decoder masked self-attention** | decoder tokens | decoder tokens | causal (no peeking ahead) |
| **Decoder cross-attention** | decoder tokens | encoder outputs | none |

In every case the formula is the same:

$$
\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V})
= \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}
$$

where $\mathbf{M}$ is an optional mask ($0$ where attention is allowed, $-\infty$ where it is forbidden). Multi-head attention wraps this computation (see `attention/multi-head-attention`).

---

## 🎭 Causal Masking

An autoregressive decoder predicts token $t$ from tokens $1 \dots t-1$ only. In a forward pass over a whole sequence, we must prevent position $i$ from attending to positions $j > i$. The mask is

$$
M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
$$

After softmax, forbidden positions get weight exactly $0$ (in code, $-\infty$ is replaced by a large negative number). Row $i$ is an attention distribution over the prefix $1 \dots i$.

---

## 🔀 Cross-Attention

In the encoder-decoder Transformer, the decoder needs information from the source sentence:

- $\mathbf{Q}$ comes from the decoder's hidden states: shape $(n_{tgt}, d_{model})$.
- $\mathbf{K}, \mathbf{V}$ come from the encoder's output: shape $(n_{src}, d_{model})$.
- The score matrix has shape $(n_{tgt}, n_{src})$: every target token scores every source token.

This is a learned alignment between output positions and input positions.

---

## 📐 Shapes

| Operation | Q | K, V | Scores | Output |
|---|---|---|---|---|
| Encoder self-attn | $(n, d_{model})$ | $(n, d_{model})$ | $(n, n)$ | $(n, d_{model})$ |
| Decoder masked self-attn | $(n_t, d_{model})$ | $(n_t, d_{model})$ | $(n_t, n_t)$ | $(n_t, d_{model})$ |
| Decoder cross-attn | $(n_t, d_{model})$ | $(n_s, d_{model})$ | $(n_t, n_s)$ | $(n_t, d_{model})$ |

---

## 📂 Practice

`practice.py` (NumPy, cross-checked with `torch.nn.functional.scaled_dot_product_attention`):

1. Implements scaled dot-product attention with an optional additive mask.
2. Applies a causal mask and verifies against PyTorch `scaled_dot_product_attention(is_causal=True)`.
3. Checks that future positions receive exactly zero attention weight.
4. Runs cross-attention with different source and target lengths and verifies the shapes.

```bash
python practice.py
```
