# Long Short-Term Memory (LSTM)

LSTM replaces the simple recurrence with a **cell state** $\mathbf{c}_t$ and three **gates** that control what is kept, written, and exposed:

$$
\begin{aligned}
\mathbf{f}_t &= \sigma(\mathbf{W}_f[\mathbf{x}_t, \mathbf{h}_{t-1}] + \mathbf{b}_f) && \text{(forget)}\\
\mathbf{i}_t &= \sigma(\mathbf{W}_i[\mathbf{x}_t, \mathbf{h}_{t-1}] + \mathbf{b}_i) && \text{(input)}\\
\mathbf{o}_t &= \sigma(\mathbf{W}_o[\mathbf{x}_t, \mathbf{h}_{t-1}] + \mathbf{b}_o) && \text{(output)}\\
\tilde{\mathbf{c}}_t &= \tanh(\mathbf{W}_c[\mathbf{x}_t, \mathbf{h}_{t-1}] + \mathbf{b}_c) && \text{(candidate)}\\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
\end{aligned}
$$

$[\mathbf{x}_t, \mathbf{h}_{t-1}]$ is concatenation, $\sigma$ is the logistic sigmoid (outputs in $(0,1)$), and $\odot$ is elementwise multiplication.

---

## 🚪 The Gates

- **Forget gate $\mathbf{f}_t$**: how much of the previous cell state to keep. If $\mathbf{f}_t \approx 1$ and $\mathbf{i}_t \approx 0$, the cell state passes through unchanged — the *constant error carousel*.
- **Input gate $\mathbf{i}_t$**: how much of the new candidate $\tilde{\mathbf{c}}_t$ to write.
- **Output gate $\mathbf{o}_t$**: how much of the cell state to expose as the hidden state.

---

## 🛤️ Why It Helps Gradients

The cell-state update is **additive** in $\mathbf{c}_{t-1}$:

$$
\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \operatorname{diag}(\mathbf{f}_t) + \text{(terms through } \mathbf{i}_t, \mathbf{o}_t\text{)}
$$

When the forget gate stays near 1, the gradient is multiplied by roughly 1 across many steps instead of by a product of small Jacobians. That preserves long-range dependencies.

---

## 🔢 Parameters

Each of the four gate sets has a weight matrix of shape $(hidden, input + hidden)$ and a bias of size $hidden$:

$$
\text{params per layer} = 4 \times \big(hidden \times (input + hidden) + hidden\big)
$$

`practice.py` combines the two bias vectors into one. PyTorch stores `bias_ih` and `bias_hh` separately, so it has $4 \times hidden$ extra parameters. PyTorch orders the gate rows as `i, f, g, o`.

---

## 📂 Practice

`practice.py` (NumPy, cross-checked with `torch.nn.LSTM`):

1. Implements the LSTM cell and runs it over a sequence.
2. Verifies the output sequence and final $(\mathbf{h}, \mathbf{c})$ against `torch.nn.LSTM`.
3. Shows that a forget gate near 1 retains a value over many steps (memory) while a forget gate near 0 erases it.
4. Compares parameter counts of LSTM and vanilla RNN at the same size.

```bash
python practice.py
```
