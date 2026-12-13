# Backpropagation for a Single Neuron

We take a sigmoid neuron with binary cross-entropy loss and compute every gradient by hand using the chain rule.

---

## 1. Forward Pass (stored values)

For one example (or a mean over a batch of $N$):

$$z = wx + b, \qquad a = \sigma(z), \qquad L = -\big[y \log a + (1-y)\log(1-a)\big]$$

We store $z$ and $a$, since the backward pass needs them.

---

## 2. Backward Pass

Chain rule through $L \to a \to z \to (w, b)$:

$$\frac{\partial L}{\partial a} = -\frac{y}{a} + \frac{1-y}{1-a}$$

$$\frac{\partial a}{\partial z} = a(1-a)$$

Multiplying these two gives a clean result:

$$\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a}\cdot a(1-a) = a - y$$

Then:

$$\frac{\partial L}{\partial w} = (a - y)\,x, \qquad \frac{\partial L}{\partial b} = (a - y)$$

For a batch of $N$ examples, average over examples: $\frac{\partial L}{\partial w} = \frac{1}{N}\sum_i (a_i - y_i) x_i$.

---

## 3. Update

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}$$

---

## 4. Manual Example

$x = 2$, $y = 1$, $w = 0.5$, $b = 0$:

- $z = 1.0$, $a = \sigma(1.0) \approx 0.7311$
- $\frac{\partial L}{\partial z} = a - y = -0.2689$
- $\frac{\partial L}{\partial w} = -0.2689 \cdot 2 \approx -0.5379$
- $\frac{\partial L}{\partial b} = -0.2689$

Note: $\frac{\partial L}{\partial z} = a - y$ is simpler than the sigmoid-with-MSE case in `derivatives-and-gradients/neuron-gradients`, which contains an extra factor $a(1-a)$. This is one reason BCE is preferred for classification.
