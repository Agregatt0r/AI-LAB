# Logits, Probabilities, and Predicted Classes

Three related but different outputs appear in every classification network. Confusing them is a common source of bugs.

| Term | What it is | Range | Example (3 classes) |
|---|---|---|---|
| **Logits** $\mathbf{z}$ | Raw scores from the last linear layer | $(-\infty, \infty)$ | $[2.0, 1.0, 0.1]$ |
| **Probabilities** $\hat{\mathbf{p}}$ | Logits passed through sigmoid or softmax | $[0, 1]$, sums to 1 (softmax) | $[0.659, 0.242, 0.099]$ |
| **Predicted class** $\hat{c}$ | $\arg\max_k \hat{p}_k$ (or threshold for binary) | discrete label | $0$ |

---

## 1. Relationship

$$\text{logits } \mathbf{z} \xrightarrow{\text{softmax / sigmoid}} \text{probabilities } \hat{\mathbf{p}} \xrightarrow{\arg\max / \text{threshold}} \text{class } \hat{c}$$

- Softmax and argmax preserve the ordering: the largest logit is always the largest probability and the predicted class.
- Probabilities are needed for the loss and for confidence. Predicted classes are needed for accuracy and for the final answer.

---

## 2. Why Use Logits Inside the Loss?

Computing $\log(\text{softmax}(\mathbf{z}))$ in two steps can overflow or underflow. Frameworks use a **log-sum-exp** formulation that works directly with logits. Losses like PyTorch's `CrossEntropyLoss` take logits as input for this reason.

---

## 3. Common Mistakes

1. Passing **probabilities** to a loss that expects **logits**, which applies softmax twice.
2. Taking `argmax` over **logits** when probabilities are needed for a threshold (the result is identical for multiclass, but not for binary thresholds other than 0).
3. Using a **0.5 threshold** on raw logits instead of on sigmoid outputs. Binary logit threshold is $z \ge 0$, equivalent to $\hat{p} \ge 0.5$.
