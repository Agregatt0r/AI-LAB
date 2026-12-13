# Momentum, RMSProp, and Adam

Plain SGD treats all parameters the same and reacts only to the current gradient. These optimizers use the history of gradients to move faster and more stably.

---

## 1. SGD with Momentum

Keep a velocity $v$ that accumulates past gradients:

$$v \leftarrow \beta v + \nabla_\theta L, \qquad \theta \leftarrow \theta - \eta v$$

- $\beta \approx 0.9$ is typical.
- Oscillating directions cancel out, consistent directions build up speed.
- Helps in narrow valleys where plain SGD zig-zags.

---

## 2. RMSProp

Keep a running average of squared gradients $s$:

$$s \leftarrow \rho s + (1-\rho)\, g^2, \qquad \theta \leftarrow \theta - \eta \frac{g}{\sqrt{s} + \epsilon}$$

- Parameters with large gradients get smaller steps, and vice versa.
- $\rho \approx 0.9$, $\epsilon \approx 10^{-8}$ for numerical stability.

---

## 3. Adam (Adaptive Moment Estimation)

Combines momentum ($m$, first moment) and RMSProp ($v$, second moment), with bias correction:

$$m \leftarrow \beta_1 m + (1-\beta_1) g, \qquad v \leftarrow \beta_2 v + (1-\beta_2) g^2$$

$$\hat{m} = \frac{m}{1-\beta_1^t}, \qquad \hat{v} = \frac{v}{1-\beta_2^t}$$

$$\theta \leftarrow \theta - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}$$

Defaults: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\eta = 10^{-3}$.

Bias correction matters early in training: without it, $m$ and $v$ start at 0 and underestimate the gradient moments.

---

## 4. Comparison

| Optimizer | Memory per parameter | Strength | Weakness |
|---|---|---|---|
| SGD | none | Simple, well understood | Sensitive to $\eta$, slow in valleys |
| Momentum | $v$ | Faster along consistent directions | Needs tuning of $\eta$ and $\beta$ |
| RMSProp | $s$ | Per-parameter step sizes | Can be unstable without tuning |
| Adam | $m, v$ | Strong default, little tuning | Can generalize slightly worse than tuned SGD in some tasks |
