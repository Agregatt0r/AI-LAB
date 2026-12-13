# Learning Rate Schedules

A **learning rate schedule** changes $\eta$ during training. A large learning rate makes fast progress early on; a smaller one lets the model settle into a minimum later.

---

## 1. Common Schedules

| Schedule | Formula | Behavior |
|---|---|---|
| Constant | $\eta_t = \eta_0$ | No change |
| Step decay | $\eta_t = \eta_0 \cdot \gamma^{\lfloor t / s \rfloor}$ | Drop by factor $\gamma$ every $s$ epochs |
| Exponential | $\eta_t = \eta_0 e^{-kt}$ | Smooth continuous decay |
| Cosine annealing | $\eta_t = \eta_{\min} + \tfrac{1}{2}(\eta_0 - \eta_{\min})(1 + \cos\tfrac{\pi t}{T})$ | Smooth decay to $\eta_{\min}$ at $T$ |

---

## 2. Warm-up

Starting with a very high learning rate can destabilize Adam or large networks. A short linear warm-up (e.g. first 5 epochs) increases $\eta$ from a small value to $\eta_0$.

---

## 3. Practical Use

- Start with a schedule that is easy to tune (step decay or cosine).
- Track training loss: if it plateaus, decay the learning rate.
