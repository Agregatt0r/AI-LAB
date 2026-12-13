# Binary Cross-Entropy (BCE)

**Binary Cross-Entropy** (also called log loss) is the standard loss for binary classification. The model outputs a probability $\hat{p} = P(y = 1 \mid x)$, and the loss measures how surprised the model is by the true label.

$$\text{BCE} = -\frac{1}{N}\sum_{i=1}^{N} \Big[ y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i) \Big]$$

- If $y = 1$, only the $\log \hat{p}$ term is active: the loss is small when $\hat{p}$ is close to 1.
- If $y = 0$, only the $\log(1-\hat{p})$ term is active: the loss is small when $\hat{p}$ is close to 0.

---

## 1. Why Cross-Entropy Instead of MSE?

With sigmoid output $\hat{p} = \sigma(z)$ and BCE, the gradient with respect to the logit is simply:

$$\frac{\partial \text{BCE}}{\partial z} = \hat{p} - y$$

With MSE on sigmoid outputs, the gradient contains an extra factor $\sigma'(z) = \hat{p}(1-\hat{p})$, which is nearly zero for confident wrong predictions. BCE avoids this slow learning on confidently wrong examples.

---

## 2. Numerical Stability

$\log(0)$ is undefined, so predictions are clipped to $[\varepsilon, 1-\varepsilon]$ with a small $\varepsilon$ (e.g. $10^{-15}$).

---

## 3. Manual Example

$y = 1$, $\hat{p} = 0.9$: $\text{BCE} = -\log(0.9) = 0.1054$ (confident and correct, small loss)

$y = 1$, $\hat{p} = 0.1$: $\text{BCE} = -\log(0.1) = 2.3026$ (confident and wrong, large loss)

---

## 4. Relation to Probability

BCE is the negative log-likelihood of a Bernoulli distribution. Minimizing BCE is equivalent to maximum likelihood estimation for binary outcomes (see `01-math/probability`).
