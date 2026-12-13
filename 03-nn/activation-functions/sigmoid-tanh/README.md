# Sigmoid and Tanh

Both are **S-shaped** (sigmoidal) activations that squash any real input into a bounded range. They were the standard choices for hidden layers before ReLU became common.

---

## 1. Sigmoid

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,(1 - \sigma(z))$$

- Output in $(0, 1)$, so it can be read as a probability (used in binary classification output).
- Maximum derivative is $\sigma'(0) = 0.25$.
- **Not zero-centered**: outputs are always positive, which can make gradient updates zig-zag.

---

## 2. Tanh

$$\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}, \qquad \tanh'(z) = 1 - \tanh^2(z)$$

- Output in $(-1, 1)$ and **zero-centered**.
- Maximum derivative is $\tanh'(0) = 1$, four times larger than sigmoid's.
- Also saturates for large $|z|$.

Tanh is a rescaled sigmoid: $\tanh(z) = 2\sigma(2z) - 1$.

---

## 3. Comparison on the Same Inputs

| $z$ | $\sigma(z)$ | $\tanh(z)$ | $\sigma'(z)$ | $\tanh'(z)$ |
|---|---|---|---|---|
| $-4$ | 0.0180 | -0.9993 | 0.0177 | 0.0013 |
| $-1$ | 0.2689 | -0.7616 | 0.1966 | 0.4200 |
| $0$ | 0.5000 | 0.0000 | 0.2500 | 1.0000 |
| $1$ | 0.7311 | 0.7616 | 0.1966 | 0.4200 |
| $4$ | 0.9820 | 0.9993 | 0.0177 | 0.0013 |

At $|z| = 4$ both derivatives are almost zero: this is **saturation**, and it causes vanishing gradients (see `derivatives-and-saturation`).

---

## 4. Manual Calculation

For $z = 1$:
- $\sigma(1) = \frac{1}{1 + e^{-1}} \approx 0.7311$
- $\sigma'(1) = 0.7311 \cdot (1 - 0.7311) \approx 0.1966$
- $\tanh(1) \approx 0.7616$, $\tanh'(1) = 1 - 0.7616^2 \approx 0.4200$
