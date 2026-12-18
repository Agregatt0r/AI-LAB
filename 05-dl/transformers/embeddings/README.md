# Embeddings

A Transformer does not read raw text: input is first turned into integer **token ids**, then each id is looked up in a learned **embedding matrix** to produce a dense vector of size $d_{model}$.

$$
\mathbf{E} \in \mathbb{R}^{V \times d_{model}}, \qquad
\mathbf{x}_t = \mathbf{E}[\text{id}_t] \in \mathbb{R}^{d_{model}}
$$

$V$ is the vocabulary size. The lookup is equivalent to multiplying a one-hot vector by $\mathbf{E}$, but implemented as an index select because it is much cheaper.

---

## 🧱 Properties

- **Learned**: the rows of $\mathbf{E}$ are parameters trained by backpropagation. Tokens used in similar contexts end up with similar vectors.
- **No order information**: an embedding maps each token independently, so positions are indistinguishable until positional encoding is added (`transformers/positional-encoding`).
- **Parameter count**: $V \times d_{model}$. Example: $V = 32{,}000$, $d_{model} = 512$ gives about 16.4M parameters.
- **Scaling**: the original Transformer multiplies the embedding by $\sqrt{d_{model}}$ before adding positional encoding, so the embedding magnitude is comparable to the positional signal. Whether this is done varies by implementation.

---

## 🧮 Shape

| Input | Output | Notes |
|---|---|---|
| `(batch, seq_len)` integer ids | `(batch, seq_len, d_model)` | Each id picks one row of $\mathbf{E}$ |

Padding tokens get their own id (often id 0) and are masked out in attention.

---

## 📂 Practice

`practice.py` (NumPy, cross-checked with `torch.nn.Embedding`):

1. Implements an embedding lookup as an index select and as a one-hot matrix product; checks they agree.
2. Verifies the lookup against `torch.nn.Embedding` with the same weight table.
3. Shows the parameter count and the $\sqrt{d_{model}}$ scaling.
4. Demonstrates that embeddings by themselves carry no information about position (the same id at different positions gets the same vector).

```bash
python practice.py
```
