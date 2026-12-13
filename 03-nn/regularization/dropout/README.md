# Dropout

**Dropout** randomly sets a fraction $p$ of activations to zero during training. Each training step therefore uses a different "thinned" sub-network, which prevents neurons from relying on specific other neurons (co-adaptation).

---

## 1. Training Mode (inverted dropout)

For a layer output $\mathbf{A}$, sample a binary mask $\mathbf{M}$ with $M_{ij} \sim \text{Bernoulli}(1-p)$ and compute

$$\tilde{\mathbf{A}} = \frac{\mathbf{M} \odot \mathbf{A}}{1-p}$$

Dividing by $1-p$ keeps the **expected** activation equal to the original value, so no change is needed at test time.

---

## 2. Inference Mode

At test time, dropout is turned off and activations are used unchanged:

$$\hat{\mathbf{A}} = \mathbf{A}$$

---

## 3. Backpropagation Through Dropout

The mask is saved in the forward pass. The gradient is multiplied by the same mask and scale:

$$\frac{\partial L}{\partial \mathbf{A}} = \frac{\mathbf{M}}{1-p} \odot \frac{\partial L}{\partial \tilde{\mathbf{A}}}$$

Dropped units receive zero gradient for that step.

---

## 4. Intuition

Dropout trains an ensemble of $2^n$ sub-networks that share weights. At test time, using the full network approximates averaging their predictions.

---

## 5. Typical Values

- $p = 0.5$ for fully connected hidden layers.
- $p = 0.1$–$0.3$ for convolutional or input layers.
