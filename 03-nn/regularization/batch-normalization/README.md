# Batch Normalization

**Batch Normalization (BatchNorm)** normalizes the activations of a layer over the current mini-batch, then rescales and shifts them with learnable parameters. It stabilizes training and reduces sensitivity to initialization and learning rate.

---

## 1. Concept

For a feature $j$ over a mini-batch of $N$ examples:

$$\mu_B = \frac{1}{N}\sum_i z_{ij}, \qquad \sigma_B^2 = \frac{1}{N}\sum_i (z_{ij} - \mu_B)^2$$

$$\hat{z}_{ij} = \frac{z_{ij} - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_{ij} = \gamma_j \hat{z}_{ij} + \beta_j$$

- $\gamma$ and $\beta$ are learnable scale and shift parameters.
- They let the network undo the normalization if that is best.

---

## 2. Why It Helps (Intuition)

- Keeps activations in a stable range, so gradients neither vanish nor explode as easily.
- Allows larger learning rates.
- Acts as a mild regularizer, because each example is normalized with batch statistics that are noisy.

The original explanation ("internal covariate shift") is debated; the practical benefits are well documented.

---

## 3. Train vs Inference

- **Training**: use the batch mean and variance $\mu_B, \sigma_B^2$.
- **Inference**: a single example has no batch, so use running averages collected during training:

$$\mu_{\text{run}} \leftarrow m\,\mu_{\text{run}} + (1-m)\mu_B$$

This is why `model.train()` and `model.eval()` matter in PyTorch, which is covered in the planned PyTorch part of the course.

---

## 4. Concept Practice

Concept first: the NumPy `practice.py` implements the forward normalization and checks its output statistics. The PyTorch comparison is in the Phase 2 PyTorch module.
