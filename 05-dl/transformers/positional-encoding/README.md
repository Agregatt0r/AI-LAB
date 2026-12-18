# Positional Encoding

Self-attention is permutation equivariant: it sees a **set** of tokens, not an ordered sequence. If we swap two tokens, their outputs swap with them and nothing else changes. Language depends on order, so the model needs a **position signal** added to the token embeddings:

$$
\mathbf{x}_t = \mathbf{E}[\text{id}_t] + \mathbf{PE}_t
$$

The original Transformer uses **sinusoidal positional encoding**:

$$
\mathbf{PE}_{pos, 2i} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad
\mathbf{PE}_{pos, 2i+1} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$pos$ is the token position ($0, 1, 2, \dots$) and $i$ indexes the dimension pair ($0 \le i < d_{model}/2$). Even dimensions get $\sin$, odd dimensions get $\cos$.

---

## 🤔 Why Sinusoids?

- **Deterministic and parameter-free**: no extra learned weights.
- **Bounded**: values stay in $[-1, 1]$ for every position.
- **Unique patterns**: each position gets a distinct vector; different wavelengths (from $2\pi$ up to $10000 \cdot 2\pi$) encode both fine and coarse offsets.
- **Relative positions**: for any fixed offset $k$, $\mathbf{PE}_{pos+k}$ is a linear function of $\mathbf{PE}_{pos}$ (a rotation in each frequency pair), so attention can learn to attend by relative distance.
- **Extrapolation**: the formula is defined for any position, though quality far beyond the training range is not guaranteed.

**Alternatives** mentioned in the literature: learned positional embeddings (a trainable table, used by BERT/GPT-style models) and relative / rotary schemes that encode distances directly.

---

## 🧮 Shape

| Tensor | Shape |
|---|---|
| Positions $pos = 0 \dots n-1$ | $(n,)$ |
| $\mathbf{PE}$ | $(n, d_{model})$ |
| Added to embeddings $(n, d_{model})$ | $(n, d_{model})$ |

---

## 📂 Practice

`practice.py` (NumPy + matplotlib):

1. Computes the sinusoidal encoding and checks values against the formula by hand.
2. Plots the encoding matrix and saves it to `results/positional_encoding.png`.
3. Shows that the dot product of two positional vectors depends on their distance.
4. Demonstrates that adding $\mathbf{PE}$ makes otherwise identical tokens at different positions distinguishable.

```bash
python practice.py
```
