# Categorical Cross-Entropy

**Categorical Cross-Entropy** is the loss for multiclass classification. Each example has $K$ classes, the target is a one-hot vector $\mathbf{y}$, and the model outputs a probability vector $\hat{\mathbf{p}}$ (produced by softmax).

$$\text{CCE} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K} y_{ik} \log \hat{p}_{ik}$$

Because $\mathbf{y}$ is one-hot, only the true class contributes:

$$\text{CCE}_i = -\log \hat{p}_{i,c_i}, \qquad c_i = \text{true class of example } i$$

---

## 1. One-Hot Encoding

| Class | One-hot target |
|---|---|
| 0 | $[1, 0, 0]$ |
| 1 | $[0, 1, 0]$ |
| 2 | $[0, 0, 1]$ |

---

## 2. Gradient with Softmax

When softmax outputs $\hat{\mathbf{p}}$ are combined with CCE, the gradient with respect to the logits is:

$$\frac{\partial \text{CCE}}{\partial z_k} = \hat{p}_k - y_k$$

This is the same simple form as BCE, which is why softmax and cross-entropy are almost always used together.

---

## 3. Manual Example

Target class $c = 1$, probabilities $\hat{\mathbf{p}} = [0.2, 0.7, 0.1]$:

$$\text{CCE} = -\log(0.7) = 0.3567$$

If the model had predicted $[0.7, 0.2, 0.1]$ (wrong class), the loss would be $-\log(0.2) = 1.6094$.

---

## 4. Relation to Binary Cross-Entropy

For $K = 2$ with one-hot targets, categorical cross-entropy is equivalent to binary cross-entropy applied to the probability of class 1.
