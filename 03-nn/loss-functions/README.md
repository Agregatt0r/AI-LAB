# Loss Functions

A **loss function** $L(\hat{y}, y)$ measures how wrong a prediction $\hat{y}$ is compared to the target $y$. Training is the search for parameters that make the loss small. The loss is the only signal that tells the optimizer what "better" means, so its choice shapes everything the network learns.

- **Prediction** $\hat{y}$: what the model outputs.
- **Target** $y$: the ground truth.
- **Cost** $J(\theta)$: the average loss over a dataset of $N$ examples, $J = \frac{1}{N}\sum_i L(\hat{y}_i, y_i)$.

---

## 📂 Directory Structure

```
loss-functions/
├── mse                            # Mean Squared Error for regression
├── binary-cross-entropy           # Binary classification with probabilities
├── categorical-cross-entropy      # Multiclass classification
├── logits-and-probabilities       # Logits vs probabilities vs predicted classes
└── loss-vs-metrics                # Training objective vs evaluation metric
```

---

## 📊 Quick Reference

| Loss | Formula | Task | Output activation |
|---|---|---|---|
| MSE | $\frac{1}{N}\sum (\hat{y}-y)^2$ | Regression | none (identity) |
| Binary cross-entropy | $-\frac{1}{N}\sum [y\log\hat{p} + (1-y)\log(1-\hat{p})]$ | Binary | sigmoid |
| Categorical cross-entropy | $-\frac{1}{N}\sum_i \sum_k y_{ik}\log \hat{p}_{ik}$ | Multiclass | softmax |

Each loss is covered in its own submodule with NumPy implementation and hand calculations.
