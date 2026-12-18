# Transformers

The **Transformer** replaces recurrence with attention. It reads the whole sequence at once, lets every token attend to every other token, and stacks identical blocks of **attention + feed-forward network** with **residual connections** and **layer normalization**.

Inside a block there are only a handful of components:

| Component | Role |
|---|---|
| [Embeddings](embeddings/README.md) | Map token ids to dense vectors |
| [Positional encoding](positional-encoding/README.md) | Inject token order (attention itself is order-blind) |
| [Attention](attention/README.md) | Mix information across tokens (causal for decoders, cross for encoder-decoder) |
| [Feed-forward network](ffn/README.md) | Transform each token's features independently |
| [Residual connections](residual-connections/README.md) | Identity path for gradients and easy optimization |
| [Layer normalization](layer-normalization/README.md) | Stabilize activations per token |
| [Encoder / Decoder](encoder-decoder/README.md) | Assemble the blocks into the full architecture |

This module stays at the architecture level. Modern LLM engineering (pretraining objectives, scaling, sampling tricks, efficient attention, KV-cache) is out of scope here.

---

## 📂 Directory Structure

```text
transformers/
├── embeddings/           # token ids -> dense vectors
├── positional-encoding/  # sinusoidal position signal
├── attention/            # causal self-attention and cross-attention
├── ffn/                  # position-wise feed-forward network
├── residual-connections/ # skip connections around sublayers
├── layer-normalization/  # per-token normalization
└── encoder-decoder/      # full encoder/decoder assembly
```

---

## 🔗 Transformer Block

```mermaid
flowchart LR
    X["x"] --> A["Attention<br/>(masked / cross as needed)"]
    X --> R1(("+"))
    A --> R1
    R1 --> LN1["LayerNorm"]
    LN1 --> F["FFN"]
    LN1 --> R2(("+"))
    F --> R2
    R2 --> LN2["LayerNorm"]
    LN2 --> O["output"]
```

The original paper applies normalization **after** the residual add (*post-norm*): `LayerNorm(x + Sublayer(x))`. Many modern implementations use *pre-norm* `x + Sublayer(LayerNorm(x))`, which trains more stably at depth.

---

## 🧰 Requirements

- `numpy`, `matplotlib` (from-scratch demos and plot)
- `torch` (cross-checks against `torch.nn`)
