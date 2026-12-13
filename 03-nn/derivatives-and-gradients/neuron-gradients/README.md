# Gradients of a Single Neuron

We now compute the gradients of the loss with respect to the parameters of one neuron. This is the simplest case of training and the building block of backpropagation (see `../../backpropagation/single-neuron`).

---

## 1. Setup

$$z = wx + b, \qquad a = \sigma(z), \qquad L = \frac{1}{2}(a - y)^2$$

---

## 2. Gradients

Apply the chain rule through $L \to a \to z \to (w, b)$:

$$\frac{\partial L}{\partial a} = a - y$$

$$\frac{\partial a}{\partial z} = \sigma'(z) = a(1 - a)$$

$$\frac{\partial z}{\partial w} = x, \qquad \frac{\partial z}{\partial b} = 1$$

Combining:

$$\frac{\partial L}{\partial w} = (a - y)\, a(1-a)\, x, \qquad \frac{\partial L}{\partial b} = (a - y)\, a(1-a)$$

Define the **error signal** $\delta = (a - y)\,a(1-a)$. Then $\frac{\partial L}{\partial w} = \delta x$ and $\frac{\partial L}{\partial b} = \delta$.

---

## 3. Interpretation

- If the prediction is too high ($a > y$), $\delta > 0$, so the update decreases $w$ when $x > 0$.
- If $a(1-a)$ is near 0 (saturated sigmoid), the gradient is tiny, even when the error is large. This is the saturation problem from `../../activation-functions/derivatives-and-saturation`.

---

## 4. Manual Example

$x = 2$, $y = 1$, $w = 0.5$, $b = 0$:

- $z = 1.0$, $a = \sigma(1.0) \approx 0.7311$
- $\delta = (0.7311 - 1)\cdot 0.7311 \cdot 0.2689 \approx -0.05288$
- $\frac{\partial L}{\partial w} = \delta \cdot 2 \approx -0.1058$
- $\frac{\partial L}{\partial b} = \delta \approx -0.0529$
