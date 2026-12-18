# Layer Normalization

**Layer normalization** normalizes each token's feature vector individually so that it has zero mean and unit variance across the $d_{model}$ features:

$$
\mu = \frac{1}{d}\sum_{j=1}^{d} x_j, \qquad
\sigma^2 = \frac{1}{d}\sum_{j=1}^{d} (x_j - \mu)^2
$$

$$
\hat{\mathbf{x}} = \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad
\mathbf{y} = \boldsymbol{\gamma} \odot \hat{\mathbf{x}} + \boldsymbol{\beta}
$$

$\boldsymbol{\gamma}, \boldsymbol{\beta} \in \mathbb{R}^{d_{model}}$ are learnable scale and shift. $\epsilon$ is a small constant for numerical stability.

---

## ⚖️ LayerNorm vs BatchNorm

| | LayerNorm | BatchNorm |
|---|---|---|
| Normalizes over | features within one sample | batch (and spatial dims) for each feature |
| Depends on batch size | no | yes |
| Train vs eval behavior | identical | uses running statistics at eval |
| Works for variable-length sequences | yes | awkward (padding corrupts statistics) |

Because it couples only features of the same token, LayerNorm is independent of batch composition and sequence length, which is why Transformers use it rather than BatchNorm.

---

## 🔁 Where It Sits

In the original Transformer it is applied **after** each residual addition (*post-norm*); many modern implementations apply it **before** each sublayer (*pre-norm*). See `residual-connections`.

---

## 📂 Practice

`practice.py` (NumPy, cross-checked with `torch.nn.LayerNorm`):

1. Implements LayerNorm from scratch.
2. Verifies it against `torch.nn.LayerNorm` with learned $\gamma = 1$, $\beta = 0$.
3. Shows the output per token has zero mean and unit variance.
4. Demonstrates shift/scale invariance: adding a constant to all features or multiplying them does not change the normalized output.

```bash
python practice.py
```
