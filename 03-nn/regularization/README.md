# Regularization and Training Stability

A network that fits the training data perfectly can still fail on new data. **Regularization** is any technique that reduces this gap between training performance and generalization. **Stability** techniques keep gradients and activations well-behaved during training.

---

## 📂 Directory Structure

```
regularization/
├── overfitting-and-splits   # Underfitting, overfitting, train/val/test, generalization
├── l2-and-weight-decay      # L1 and L2 penalties, weight decay
├── dropout                  # Random neuron deactivation, implemented from scratch
├── batch-normalization      # Concept first, then PyTorch
└── early-stopping           # Stopping at the best validation loss
```

---

## 📊 Quick Reference

| Technique | Mechanism | Main effect |
|---|---|---|
| L2 / weight decay | Penalizes $\lVert \mathbf{W} \rVert^2$ | Smaller weights, smoother functions |
| L1 | Penalizes $\lVert \mathbf{W} \rVert_1$ | Sparse weights |
| Dropout | Randomly zeroes activations during training | Prevents co-adaptation of neurons |
| Batch Normalization | Normalizes activations per mini-batch | Stabilizes and speeds training |
| Early stopping | Stops when validation loss rises | Prevents late-stage overfitting |
| Data augmentation | Transforms inputs (flips, crops, noise) | More effective data |

---

## 🔗 Relation to Other Modules

- Overfitting is measured with the loss gap described in `overfitting-and-splits`.
- Vanishing and exploding gradients are covered in `../backpropagation/vanishing-exploding` and `../optimizers/initialization`.
