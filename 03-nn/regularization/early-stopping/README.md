# Early Stopping

**Early stopping** monitors the validation loss during training and stops when it has not improved for a set number of epochs (the **patience**). The parameters from the best epoch are kept.

---

## 1. Algorithm

```
best_val = inf, wait = 0
for each epoch:
    train one epoch
    val_loss = evaluate on validation set
    if val_loss < best_val:
        best_val = val_loss; save parameters; wait = 0
    else:
        wait += 1
        if wait >= patience: stop and restore best parameters
```

---

## 2. Why It Works

Early in training, the model learns the general pattern and both losses fall. Later, it starts fitting noise: training loss keeps falling while validation loss rises. Stopping at the minimum of validation loss picks the model before overfitting.

---

## 3. Practical Notes

- Use the **validation** set for early stopping, not the test set.
- Choose patience to tolerate noise (e.g. 5–20 epochs).
- Save the best checkpoint, not the last one.
