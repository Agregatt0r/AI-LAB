# Overfitting, Underfitting, and Data Splits

A model should perform well on data it has **never seen**. Generalization is the ability to do so.

---

## 1. Underfitting and Overfitting

| | Underfitting | Good fit | Overfitting |
|---|---|---|---|
| Train loss | High | Low | Very low |
| Validation loss | High | Low | High (and rising) |
| Cause | Model too small or training too short | Balanced | Model too large, too little data, too long training |

A network with many more parameters than data points can memorize the training set. Its training loss goes to zero while validation loss rises.

---

## 2. Train / Validation / Test Split

- **Train**: used to fit the parameters.
- **Validation**: used to choose hyperparameters (width, learning rate, regularization strength) and for early stopping.
- **Test**: used once, at the very end, to report the final performance.

Typical split: 70% / 15% / 15% or 80% / 10% / 10%. The test set must never influence training decisions, or the reported score is optimistic.

---

## 3. Generalization Gap

$$\text{gap} = L_{\text{val}} - L_{\text{train}}$$

A growing gap while training continues is the signature of overfitting.

---

## 4. Effect of Network Size

- Larger networks have more capacity: they can fit more complex functions and also more noise.
- With enough regularization (L2, dropout, early stopping), large networks often generalize better than small ones.
- Capacity should be matched to the amount of data and the complexity of the task.
