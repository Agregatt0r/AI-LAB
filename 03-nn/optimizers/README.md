# Optimizers and Gradient Descent

An **optimizer** decides how to turn gradients into parameter updates. The gradient tells us the direction; the optimizer decides the step size, the memory of past gradients, and how stable the process is.

$$\theta \leftarrow \theta - \eta \cdot \text{update}(\nabla_\theta L)$$

Plain gradient descent is simple but slow and sensitive to the learning rate. Modern optimizers add momentum, per-parameter scaling, and schedules, while initialization determines where training starts.

---

## 📂 Directory Structure

```
optimizers/
├── gradient-descent        # Batch, SGD, mini-batch, epochs, iterations, learning rate
├── momentum-rmsprop-adam   # SGD with Momentum, RMSProp, Adam
├── learning-rate-schedules # Step, exponential, cosine decay
└── initialization          # Xavier/Glorot, He, gradient clipping, why init matters
```

---

## 📊 Quick Reference

| Optimizer | Update rule | Key idea |
|---|---|---|
| SGD | $\theta \leftarrow \theta - \eta g$ | Step against the gradient |
| SGD + Momentum | $v \leftarrow \beta v + g$, $\theta \leftarrow \theta - \eta v$ | Accumulate a velocity |
| RMSProp | $s \leftarrow \rho s + (1-\rho) g^2$, $\theta \leftarrow \theta - \eta \frac{g}{\sqrt{s}+\epsilon}$ | Scale by recent gradient magnitude |
| Adam | Momentum + RMSProp with bias correction | Adaptive, robust default |

Here $g = \nabla_\theta L$ is the current gradient.
