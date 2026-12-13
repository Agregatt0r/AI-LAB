# L1 and L2 Regularization, Weight Decay

Regularization adds a penalty on the size of the weights to the loss. Large weights let a model react strongly to small input changes, which is a sign of memorization.

$$J(\theta) = L(\theta) + \lambda\, R(\theta)$$

---

## 1. L2 Regularization

$$R(\mathbf{W}) = \tfrac{1}{2}\lVert \mathbf{W} \rVert_2^2 = \tfrac{1}{2}\sum_{ij} W_{ij}^2$$

Gradient of the penalty: $\frac{\partial}{\partial \mathbf{W}}\left(\lambda \tfrac{1}{2}\lVert\mathbf{W}\rVert^2\right) = \lambda \mathbf{W}$.

Update:

$$\mathbf{W} \leftarrow \mathbf{W} - \eta\left(\nabla_{\mathbf{W}} L + \lambda \mathbf{W}\right)$$

Effect: weights shrink towards zero at every step, unless the data strongly requires them.

---

## 2. Weight Decay

For SGD, L2 regularization and **weight decay** are equivalent:

$$\mathbf{W} \leftarrow (1 - \eta\lambda)\mathbf{W} - \eta \nabla_{\mathbf{W}} L$$

For adaptive optimizers such as Adam, they differ. **AdamW** applies the decay directly to the weights, which is why it is preferred when weight decay is intended.

---

## 3. L1 Regularization

$$R(\mathbf{W}) = \lVert \mathbf{W} \rVert_1 = \sum_{ij} |W_{ij}|$$

The gradient is $\lambda\,\operatorname{sign}(\mathbf{W})$, a constant pull towards zero. L1 drives many weights to exactly zero, producing **sparse** models.

| | L1 | L2 |
|---|---|---|
| Penalty | $\sum \lvert w\rvert$ | $\sum w^2$ |
| Effect on weights | Sparse (many exact zeros) | Small but nonzero |
| Gradient | $\lambda\,\text{sign}(w)$ | $\lambda w$ |

---

## 4. Choosing $\lambda$

$\lambda$ is a hyperparameter selected on the **validation set** (see `overfitting-and-splits`). Too small: no effect. Too large: underfitting.

---

## 5. Manual Example

For $w = 2$, $\lambda = 0.1$, $\eta = 0.5$, and data gradient $\nabla L = 1$:

- Without penalty: $w \leftarrow 2 - 0.5 \cdot 1 = 1.5$
- With L2: $w \leftarrow 2 - 0.5 (1 + 0.1 \cdot 2) = 2 - 0.6 = 1.4$

The penalty pulls the weight further towards zero.
