# Loss vs Evaluation Metrics

**Loss** and **evaluation metrics** both compare predictions to targets, but they serve different purposes.

| | Loss | Evaluation metric |
|---|---|---|
| **Purpose** | Guides training: must be differentiable | Reports model quality to humans |
| **Used by** | Optimizer (gradients) | Developer, stakeholders |
| **Examples** | MSE, BCE, CCE | Accuracy, precision, recall, F1, R² |
| **Must be differentiable?** | Yes | No |
| **Sensitive to** | Confidence of predictions | Final decisions (threshold, argmax) |

---

## 1. Example: Accuracy vs Cross-Entropy

Two classifiers on the same 4 examples with true labels $y = [1, 1, 0, 0]$. Both predict $\hat{p} = P(y=1 \mid x)$, and both are on the correct side of 0.5:

- Model A: $\hat{p} = [0.51, 0.52, 0.49, 0.48]$, very uncertain.
- Model B: $\hat{p} = [0.99, 0.98, 0.01, 0.02]$, very confident.

Accuracy is 100% for both, but BCE is much lower for Model B. Training with loss rewards confidence; reporting with accuracy only tells you the decision.

---

## 2. Why Not Train on Accuracy?

Accuracy is piecewise constant: a small change in weights rarely changes it, so its gradient is zero almost everywhere. Optimizers cannot use it. Cross-entropy is a smooth surrogate that tracks accuracy while providing useful gradients.

---

## 3. Practical Rule

- Train with a differentiable **loss**.
- Select and report with **metrics** that match the business goal (for example, F1 for imbalanced classes, or MAE for regression with outliers).
