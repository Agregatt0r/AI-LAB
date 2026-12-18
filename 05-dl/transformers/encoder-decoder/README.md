# Encoder and Decoder

The Transformer is built by stacking identical blocks. The **encoder** maps the input sequence to contextual representations; the **decoder** generates the output sequence one token at a time, reading both its own past outputs and the encoder's representations.

---

## 🧱 Encoder Block

Each encoder layer has two sublayers, each wrapped in a residual connection and layer normalization:

```text
x ──► multi-head self-attention (bidirectional) ──► add & norm ──► FFN ──► add & norm ──► output
```

- **Self-attention**: every input token attends to every other input token (no mask).
- **FFN**: position-wise nonlinear transform.
- Stacking $N$ layers (original paper: $N = 6$) progressively builds contextual features.
- Output shape: $(n_{src}, d_{model})$.

---

## 🧱 Decoder Block

Each decoder layer has **three** sublayers:

```text
y ──► masked self-attention ──► add & norm ──► cross-attention (K,V from encoder) ──► add & norm ──► FFN ──► add & norm
```

- **Masked self-attention**: causal mask, so position $i$ only sees positions $\le i$.
- **Cross-attention**: queries from the decoder, keys and values from the encoder output.
- **FFN**: position-wise nonlinear transform.
- Output shape: $(n_{tgt}, d_{model})$.
- A linear projection maps the decoder output to logits over the vocabulary; softmax gives next-token probabilities.

---

## 🧭 Three Architecture Families

| Architecture | Attention | Example use |
|---|---|---|
| **Encoder-decoder** | encoder self-attn, decoder masked self-attn + cross-attn | Sequence-to-sequence (translation) |
| **Encoder-only** | bidirectional self-attention | Classification, embeddings (BERT-style) |
| **Decoder-only** | causal self-attention | Autoregressive generation (GPT-style) |

This module builds an encoder-decoder, which contains all the components; decoder-only and encoder-only are subsets of the same blocks.

---

## 📐 Shape Flow (encoder-decoder)

| Stage | Shape |
|---|---|
| Source ids + embedding + PE | $(n_{src}, d_{model})$ |
| Encoder output | $(n_{src}, d_{model})$ |
| Target ids + embedding + PE | $(n_{tgt}, d_{model})$ |
| Decoder cross-attention scores | $(n_{tgt}, n_{src})$ |
| Decoder output | $(n_{tgt}, d_{model})$ |
| Logits | $(n_{tgt}, V)$ |

---

## 📂 Practice

`practice.py` (PyTorch, small blocks built from scratch):

1. Builds a minimal encoder block and prints input/output shapes.
2. Builds a minimal decoder block with a causal mask and cross-attention.
3. Shows causality: changing a future target token does not change earlier decoder outputs.
4. Shows the encoder is permutation equivariant (order comes only from positional encoding).

```bash
python practice.py
```
