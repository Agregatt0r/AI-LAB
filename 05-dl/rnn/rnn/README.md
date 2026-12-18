# Vanilla RNN

An RNN maps a sequence $\mathbf{x}_1, \dots, \mathbf{x}_T$ to a sequence of hidden states:

$$
\mathbf{h}_t = \tanh\big(\mathbf{W}_x \mathbf{x}_t + \mathbf{W}_h \mathbf{h}_{t-1} + \mathbf{b}\big), \qquad \mathbf{h}_0 = \mathbf{0}
$$

An optional output at each step is $\hat{\mathbf{y}}_t = \operatorname{softmax}(\mathbf{W}_o \mathbf{h}_t + \mathbf{b}_o)$.

---

## 🔁 Unrolling

Unrolling in time turns the recurrence into a deep feed-forward chain in which **every step shares the same weights** $\mathbf{W}_x, \mathbf{W}_h$:

```text
x₁      x₂      x₃      ...      x_T
 │       │       │               │
 ▼       ▼       ▼               ▼
h₁ ───► h₂ ───► h₃ ───► ... ───► h_T
```

The hidden state $\mathbf{h}_t$ is the only channel through which earlier inputs reach later outputs. This is a **fixed-size bottleneck**.

---

## ⏳ Backpropagation Through Time (BPTT)

The loss sums over time steps, $L = \sum_t L_t$, and gradients flow backward through the unrolled chain. The gradient with respect to an early hidden state is a product of Jacobians:

$$
\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_1}
= \prod_{t=2}^{T} \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}}
= \prod_{t=2}^{T} \operatorname{diag}\!\big(1 - \tanh^2(z_t)\big)\,\mathbf{W}_h
$$

- If the factors are consistently $< 1$ (e.g. $\tanh' \le 1$ and small weights), the product **vanishes**: $\mathbf{h}_1$ has almost no influence on $L$. Long-range dependencies are lost.
- If the factors are $> 1$, the product **explodes**: unstable training.

This is the same mechanism as vanishing gradients in deep feed-forward nets (`03-nn/backpropagation/vanishing-exploding`), but the repetition happens along time instead of depth.

**Practical truncation:** training on very long sequences usually uses *truncated BPTT* — the forward pass is unrolled for $k$ steps and the gradient is not propagated back beyond that window.

---

## ⚠️ Why RNNs Are Not Enough

- The hidden state must compress the whole past into a fixed vector.
- Long chains of multiplicative Jacobians vanish/explode.
- Steps are sequential, so training cannot fully parallelize over time.

LSTM and GRU add **gated additive paths** that let gradients flow across many steps; Attention removes the bottleneck entirely.

---

## 📂 Practice

`practice.py` (NumPy, cross-checked with `torch.nn.RNN`):

1. Implements the recurrence step by step and prints the hidden states.
2. Verifies the output and final hidden state against `torch.nn.RNN` with copied weights.
3. Measures how the gradient of the last hidden state with respect to the first input shrinks as the recurrence weight decreases (vanishing gradient).
4. Shows that the RNN output at step 0 does not depend on future inputs (causality).

```bash
python practice.py
```
