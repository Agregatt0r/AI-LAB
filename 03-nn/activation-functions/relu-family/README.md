# ReLU Family

**ReLU (Rectified Linear Unit)** and its variants have become the default activation for hidden layers in modern networks.

---

## 1. ReLU

$$\text{ReLU}(z) = \max(0, z), \qquad \text{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}$$

Advantages:
- **No saturation for positive inputs**: the gradient is exactly 1, so it does not shrink through many layers.
- **Cheap to compute**: a comparison instead of an exponential.
- **Sparse activations**: many neurons output exactly 0.

Disadvantage: **dead ReLU problem** (see below).

---

## 2. Leaky ReLU

$$\text{LeakyReLU}(z) = \begin{cases} z & z > 0 \\ \alpha z & z \le 0 \end{cases}, \qquad \alpha \text{ is small, e.g. } 0.01$$

The negative slope $\alpha$ keeps a nonzero gradient for negative inputs, so a neuron can always recover.

---

## 3. Dead ReLU Problem

If a neuron's weighted sum $z$ is negative for every training example, its gradient is always 0. Its weights never update, and the neuron is permanently "dead" and outputs 0.

Common causes:
- Large learning rate pushing biases or weights to strongly negative values.
- Poor initialization (see `optimizers/initialization`).

Remedies: Leaky ReLU, careful learning rate, He initialization.

---

## 4. Why ReLU for Hidden Layers?

- Gradient does not vanish for positive activations, unlike sigmoid and tanh.
- Faster training in deep networks in practice.
- Output is not bounded, which suits hidden layers (the output layer decides the range).
