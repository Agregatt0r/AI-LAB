# Softmax

**Softmax** converts a vector of real-valued scores (logits) $\mathbf{z} \in \mathbb{R}^K$ into a probability distribution over $K$ classes.

$$\text{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

Properties:
- Every output lies in $(0, 1)$.
- Outputs sum to 1, so they form a valid probability distribution.
- Larger scores get exponentially more probability mass.
- Softmax is **shift-invariant**: $\text{softmax}(\mathbf{z}) = \text{softmax}(\mathbf{z} + c)$ for any constant $c$.

---

## 1. Numerical Stability

Large logits make $e^{z}$ overflow. Subtracting the maximum uses the shift invariance:

$$\text{softmax}(\mathbf{z})_k = \frac{e^{z_k - \max_j z_j}}{\sum_j e^{z_j - \max_j z_j}}$$

---

## 2. Why Softmax for Multiclass Classification?

- It gives one probability per class, and the probabilities sum to 1.
- Combined with **categorical cross-entropy** (see `loss-functions`), the gradient with respect to the logits simplifies to $\hat{\mathbf{y}} - \mathbf{y}$.
- For **two classes**, softmax reduces to sigmoid: $\text{softmax}([z_1, z_2])_1 = \sigma(z_1 - z_2)$.

---

## 3. Derivative

Softmax has a Jacobian matrix $J_{kj} = \frac{\partial s_k}{\partial z_j} = s_k(\delta_{kj} - s_j)$, where $s = \text{softmax}(\mathbf{z})$ and $\delta_{kj}$ is the Kronecker delta. In practice, softmax is combined with cross-entropy, so this full Jacobian is rarely needed.

---

## 4. Manual Example

$\mathbf{z} = [2.0, 1.0, 0.1]$:

$$e^{2.0} = 7.389,\quad e^{1.0} = 2.718,\quad e^{0.1} = 1.105, \quad \sum = 11.212$$

$$\text{softmax}(\mathbf{z}) \approx [0.659,\ 0.242,\ 0.099]$$

The highest score wins the most probability, but every class keeps some.
