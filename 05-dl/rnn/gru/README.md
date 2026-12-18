# Gated Recurrent Unit (GRU)

GRU is a simpler alternative to LSTM. It keeps only the hidden state and uses **two gates**:

$$
\begin{aligned}
\mathbf{r}_t &= \sigma(\mathbf{W}_r[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_r) && \text{(reset)}\\
\mathbf{z}_t &= \sigma(\mathbf{W}_z[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_z) && \text{(update)}\\
\tilde{\mathbf{h}}_t &= \tanh(\mathbf{W}_h[\mathbf{r}_t \odot \mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_h) && \text{(candidate)}\\
\mathbf{h}_t &= (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t
\end{aligned}
$$

- **Reset gate $\mathbf{r}_t$**: how much of the previous hidden state to consider when proposing a new candidate. If $r \approx 0$, the candidate ignores the past.
- **Update gate $\mathbf{z}_t$**: how much to replace the old hidden state with the candidate. It plays the role of both LSTM's input and forget gates.
- There is **no separate cell state** — the hidden state is the memory.

> **PyTorch convention:** `torch.nn.GRU` computes the candidate as
> $\mathbf{n}_t = \tanh(\mathbf{W}_{in}\mathbf{x}_t + \mathbf{b}_{in} + \mathbf{r}_t \odot (\mathbf{W}_{hn}\mathbf{h}_{t-1} + \mathbf{b}_{hn}))$
> and updates $\mathbf{h}_t = (1 - \mathbf{z}_t)\odot \mathbf{n}_t + \mathbf{z}_t \odot \mathbf{h}_{t-1}$.
> That is the same model with the update gate's polarity reversed. The gate order in PyTorch's weight matrix is `r, z, n`.

---

## ⚖️ GRU vs LSTM

| | LSTM | GRU |
|---|---|---|
| States | hidden $\mathbf{h}$, cell $\mathbf{c}$ | hidden $\mathbf{h}$ only |
| Gates | forget, input, output (3) + candidate | reset, update (2) + candidate |
| Parameters per layer | $4 \times (h \times (in + h) + h)$ | $3 \times (h \times (in + h) + h)$ |
| Long-range memory | explicit cell state | through the update gate |

In practice both perform similarly on many tasks; GRU trains faster because it is smaller.

---

## 📂 Practice

`practice.py` (NumPy, cross-checked with `torch.nn.GRU`):

1. Implements the GRU cell using PyTorch's gate convention and runs a sequence.
2. Verifies the output and final hidden state against `torch.nn.GRU`.
3. Shows the reset gate suppressing the previous state and the update gate interpolating between past and candidate.
4. Compares parameter counts of GRU, LSTM, and vanilla RNN at the same size.

```bash
python practice.py
```
