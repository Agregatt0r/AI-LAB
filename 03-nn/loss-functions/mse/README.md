# Mean Squared Error (MSE)

**Mean Squared Error** is the standard loss for regression: it averages the squared difference between predictions and targets.

$$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$

---

## 1. Properties

- Always $\ge 0$; zero only when every prediction is exact.
- Squaring penalizes large errors much more than small ones (an error of 4 costs 16, an error of 1 costs 1).
- Differentiable everywhere, which makes it convenient for gradient descent.
- Sensitive to **outliers**, because a single large error dominates the sum.

---

## 2. Gradient

$$\frac{\partial \text{MSE}}{\partial \hat{y}_i} = \frac{2}{N}(\hat{y}_i - y_i)$$

The gradient is proportional to the error: large errors produce large updates, and the update shrinks as the prediction converges.

---

## 3. Manual Example

Targets $y = [3, -1, 2]$, predictions $\hat{y} = [2.5, 0.0, 2.0]$:

Errors: $[-0.5, 1.0, 0.0]$, squared: $[0.25, 1.0, 0.0]$

$$\text{MSE} = \frac{0.25 + 1.0 + 0.0}{3} = 0.4167$$

---

## 4. When to Use

Use MSE when the target is a continuous value and errors should be penalized symmetrically. For classification, MSE on probabilities gives weak gradients for confident wrong answers, so cross-entropy is preferred (see `binary-cross-entropy`).
