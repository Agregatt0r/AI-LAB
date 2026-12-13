# Weight Initialization and Gradient Clipping

Training starts from initial weights. Their scale controls whether signals and gradients shrink or grow through the layers. Wrong initialization can stop learning before it starts.

---

## 1. Why Not Zero?

If all weights are zero, every neuron in a layer computes the same output and receives the same gradient. They stay identical forever (**symmetry problem**). Weights must be random, but the *scale* matters.

---

## 2. Scale Problem

If each layer multiplies the signal by a factor $c$, after $L$ layers the signal scales by $c^L$:

- $c = 0.5$, $L = 10$: signal $\approx 10^{-3}$ (vanishes).
- $c = 2$, $L = 10$: signal $\approx 10^{3}$ (explodes).

For a dense ReLU layer of width $d$ with weights $\mathcal{N}(0, \sigma^2)$, the per-layer factor on the activation std is about $\sqrt{d\,\sigma^2/2}$. With $d = 256$: $\sigma = 0.01$ gives $\approx 0.11$ per layer (vanishes), while $\sigma = 0.5$ gives $\approx 5.7$ per layer (explodes). Only a width-aware scale such as He, $\sigma^2 = 2/d$, keeps it near 1.

Good initialization keeps the variance of activations and gradients roughly constant across layers.

---

## 3. Xavier / Glorot Initialization

For sigmoid and tanh activations, with $d_{\text{in}}$ inputs and $d_{\text{out}}$ outputs:

$$W \sim \mathcal{U}\left(-\sqrt{\tfrac{6}{d_{\text{in}}+d_{\text{out}}}},\ \sqrt{\tfrac{6}{d_{\text{in}}+d_{\text{out}}}}\right) \quad \text{or} \quad W \sim \mathcal{N}\left(0, \tfrac{2}{d_{\text{in}}+d_{\text{out}}}\right)$$

Balances the variance of forward activations and backward gradients.

---

## 4. He Initialization

For ReLU, which zeroes half of the activations, the variance must be doubled:

$$W \sim \mathcal{N}\left(0, \tfrac{2}{d_{\text{in}}}\right)$$

This is the default used in `forward-propagation/dense-layer` and in this module's examples.

---

## 5. Gradient Clipping

When gradients explode, rescale the whole gradient vector if its norm exceeds $c$:

$$\mathbf{g} \leftarrow \mathbf{g} \cdot \min\left(1, \frac{c}{\lVert \mathbf{g} \rVert_2}\right)$$

The direction is kept; only the magnitude is limited. Commonly used in RNNs and Transformers.

---

## 6. Why Bad Initialization Hurts

| Problem | Symptom | Fix |
|---|---|---|
| Too small | Loss barely moves, vanishing gradients | He/Xavier scale |
| Too large | Loss `NaN`, exploding gradients | Smaller scale, clipping |
| Identical (zero) | Neurons never differentiate | Random init |
| ReLU with wrong scale | Many dead units | He initialization |
