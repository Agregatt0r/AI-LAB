# Recurrent Neural Networks (RNN)

A **recurrent neural network** processes a sequence one element at a time while keeping a **hidden state** that carries information from earlier steps:

$$
\mathbf{h}_t = \tanh\big(\mathbf{W}_x \mathbf{x}_t + \mathbf{W}_h \mathbf{h}_{t-1} + \mathbf{b}\big)
$$

The same weights are reused at every step, so the network can accept sequences of any length. The price is that information must pass through every step, which makes long-range dependencies hard to learn — the motivation for LSTM and GRU.

---

## 📂 Directory Structure

```text
rnn/
├── rnn/    # Vanilla RNN: hidden state, unrolling, BPTT, vanishing gradients
├── lstm/   # Long Short-Term Memory: forget/input/output gates, cell state
└── gru/    # Gated Recurrent Unit: update and reset gates
```

---

## 📊 Quick Reference

| Model | State | Main update | Strength / weakness |
|---|---|---|---|
| RNN | $\mathbf{h}_t$ | $\mathbf{h}_t = \tanh(\mathbf{W}_x\mathbf{x}_t + \mathbf{W}_h\mathbf{h}_{t-1})$ | Simple; gradients vanish/explode over long sequences |
| LSTM | $\mathbf{h}_t, \mathbf{c}_t$ | gate the cell state with $f, i, o$ gates | Additive cell-state path preserves long-range information |
| GRU | $\mathbf{h}_t$ | update gate $z$, reset gate $r$ | Fewer parameters than LSTM, no separate cell state |

All three exist in `torch.nn` (`RNN`, `LSTM`, `GRU`) and share the `(seq_len, batch, features)` convention (`batch_first=True` changes this to `(batch, seq_len, features)`).
