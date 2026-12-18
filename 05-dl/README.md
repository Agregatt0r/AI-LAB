# 05-dl: Modern Deep Learning — RNNs, Attention, Transformers

Modern sequence models are built from three ideas: **recurrence** (RNNs), **attention** (Query/Key/Value), and the **Transformer** block, which replaces recurrence with attention. This directory covers those ideas at a conceptual level: how each one works, why it replaced the previous one, and how the pieces fit together inside a Transformer.

This phase builds on `03-nn` (forward/backward propagation, activation functions) and `04-cnn` (residual connections, normalization, BatchNorm). It does **not** cover modern LLM engineering (pretraining recipes, sampling, KV-cache, quantization, RLHF) — only the core architecture.

Each module has a `README.md` with theory and a directory of concept folders. Each concept folder contains its own `README.md` and a runnable `practice.py` (NumPy from scratch, cross-checked against PyTorch where useful).

---

## 🗺️ Roadmap & Modules

| # | Module | Core Focus | Why it matters |
|---|---|---|---|
| 1 | **[RNN](rnn/README.md)** | Recurrence, hidden state, BPTT, LSTM, GRU | First architecture for sequences; shows the vanishing-gradient problem and gating solutions. |
| 2 | **[Attention](attention/README.md)** | Query, Key, Value, scaled dot-product, self-attention, multi-head | Lets a model look directly at any position instead of squeezing everything into one hidden state. |
| 3 | **[Transformers](transformers/README.md)** | Embeddings, positional encoding, attention, FFN, residual, LayerNorm, encoder/decoder | The stack that powers modern language models: attention + FFN + residual + normalization. |

---

## 📂 Directory Structure

```text
05-dl/
├── rnn/
│   ├── rnn/                   # vanilla RNN, hidden state, unrolling, BPTT
│   ├── lstm/                  # gates, cell state, gradient flow
│   └── gru/                   # update and reset gates
├── attention/
│   ├── query-key-value/       # Q, K, V and the retrieval analogy
│   ├── self-attention/        # scaled dot-product attention on one sequence
│   └── multi-head-attention/  # parallel heads, concat, output projection
└── transformers/
    ├── embeddings/            # token ids -> dense vectors
    ├── positional-encoding/   # sinusoidal position signal
    ├── attention/             # causal self-attention and cross-attention
    ├── ffn/                   # position-wise feed-forward network
    ├── residual-connections/  # skip connections around sublayers
    ├── layer-normalization/   # per-token normalization
    └── encoder-decoder/       # full encoder/decoder assembly
```

---

## 🔗 How the Pieces Connect

```mermaid
flowchart LR
    T["Tokens"] --> E["Embeddings"]
    E --> P["+ Positional encoding"]
    P --> ENC["Encoder block x N<br/>self-attention + FFN"]
    P --> DEC["Decoder block x N<br/>masked self-attn + cross-attn + FFN"]
    ENC --> DEC
    DEC --> O["Linear -> probabilities"]
```

---

## 🧰 Requirements

- Python 3.10+
- `numpy`, `matplotlib` (from-scratch exercises and plots)
- `torch` (cross-checks against PyTorch)

```bash
pip install numpy matplotlib torch
cd 05-dl/attention/self-attention && python practice.py
```
