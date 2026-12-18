# Feed-Forward Network (FFN)

Each Transformer block applies a **position-wise feed-forward network** to every token independently. "Position-wise" means the same small MLP is applied to each row of the $(n, d_{model})$ matrix, with no mixing between positions.

$$
\operatorname{FFN}(\mathbf{x}) = \operatorname{ReLU}(\mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2
$$

$$
\mathbf{W}_1 \in \mathbb{R}^{d_{model} \times d_{ff}}, \qquad
\mathbf{W}_2 \in \mathbb{R}^{d_{ff} \times d_{model}}
$$

The inner dimension is typically $d_{ff} = 4\,d_{model}$ (in the original paper: $d_{model} = 512$, $d_{ff} = 2048$). Modern variants swap ReLU for GELU or use gated variants such as SwiGLU.

---

## 🧩 Why an FFN?

- **Attention mixes across tokens** (each token gathers information from other tokens); **the FFN mixes across features** (each token combines its own features nonlinearly).
- It adds the nonlinear capacity of the block: attention alone is mostly a weighted average of value vectors.
- Being position-wise, it is a single matrix multiply across all positions and parallelizes well.

---

## 🔢 Parameters

Per block, ignoring biases:

$$
\text{params} = 2 \times d_{model} \times d_{ff}
$$

With $d_{model} = 512$, $d_{ff} = 2048$: $2 \times 512 \times 2048 = 2{,}097{,}152$ weights (plus $2048 + 512$ biases). The FFN is often the largest part of a Transformer block — about two-thirds of its parameters.

---

## 📐 Shapes

| Tensor | Shape |
|---|---|
| Input (all tokens) | $(n, d_{model})$ |
| Hidden after $\mathbf{W}_1$ | $(n, d_{ff})$ |
| Output after $\mathbf{W}_2$ | $(n, d_{model})$ |

---

## 📂 Practice

`practice.py` (NumPy, cross-checked with `torch.nn`):

1. Implements the position-wise FFN in NumPy.
2. Verifies it against a `torch.nn.Sequential(Linear, ReLU, Linear)` with copied weights.
3. Checks position-wise independence: changing one token's input does not change other tokens' outputs.
4. Prints the parameter count for the canonical $512 \to 2048 \to 512$ FFN.

```bash
python practice.py
```
