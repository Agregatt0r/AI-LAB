# Gradient Descent Variants

All variants use the same update $\theta \leftarrow \theta - \eta \nabla_\theta L$. They differ in **how many examples** are used to estimate the gradient.

---

## 1. Batch Gradient Descent

Use all $N$ examples per step:

$$\nabla_\theta J = \frac{1}{N}\sum_{i=1}^{N} \nabla_\theta L_i$$

- Exact gradient, smooth loss curve.
- Expensive for large datasets: one update per full pass.

---

## 2. Stochastic Gradient Descent (SGD)

Use one random example per step:

$$\nabla_\theta L_i \approx \nabla_\theta J$$

- Very noisy, but many cheap updates.
- The noise can help escape shallow local minima.

---

## 3. Mini-batch Gradient Descent

Use a batch of $B$ examples (typically 32 to 512):

- Good balance: vectorized NumPy/GPU computation and moderate noise.
- This is what most deep learning uses in practice, and what "SGD" usually means in frameworks.

---

## 4. Terminology

| Term | Meaning |
|---|---|
| **Iteration** | One parameter update (one batch) |
| **Epoch** | One full pass over the training data |
| **Batch size** $B$ | Examples per update |
| **Iterations per epoch** | $\lceil N / B \rceil$ |

Example: $N = 1000$, $B = 100$ gives 10 iterations per epoch. After 5 epochs there are 50 iterations.

---

## 5. Learning Rate $\eta$

- **Too small**: training is slow and may stall.
- **Too large**: loss oscillates or diverges.
- Just right: loss decreases steadily.

The effect of $\eta$ is tested in `practice.py`.
