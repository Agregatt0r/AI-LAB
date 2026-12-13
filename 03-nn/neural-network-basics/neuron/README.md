# Neuron: Weights, Bias, and Weighted Sum

A **neuron** is the basic unit of a neural network. It takes a vector of inputs, combines them using learnable **weights** and a **bias**, and produces a single number.

---

## 1. Components

- **Inputs** $\mathbf{x} = [x_1, \dots, x_n]$: features of one example.
- **Weights** $\mathbf{w} = [w_1, \dots, w_n]$: control how strongly each input influences the output. Positive weight → input increases the output; negative weight → input decreases it.
- **Bias** $b$: a shift that lets the neuron fire even when inputs are zero, and moves the decision threshold.

---

## 2. Weighted Sum

$$z = \mathbf{w}^\top \mathbf{x} + b = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b$$

The weighted sum is a **linear** function of the inputs. The output $a = f(z)$ is obtained by applying an activation function (see `activation-functions`).

For a single scalar input, $z = wx + b$ is the equation of a line: $w$ controls the slope, $b$ controls the intercept.

---

## 3. Geometric Meaning

- The weight vector $\mathbf{w}$ is perpendicular to the decision boundary $\mathbf{w}^\top \mathbf{x} + b = 0$.
- The bias $b$ shifts that boundary away from the origin.

---

## 4. Manual Calculation

Inputs $\mathbf{x} = [1.0,\ 2.0,\ 3.0]$, weights $\mathbf{w} = [0.5,\ -1.0,\ 0.25]$, bias $b = 0.5$:

$$z = 0.5(1.0) + (-1.0)(2.0) + 0.25(3.0) + 0.5 = 0.5 - 2.0 + 0.75 + 0.5 = -0.25$$

With a sigmoid activation: $a = \dfrac{1}{1 + e^{0.25}} \approx 0.4378$.

---

## 5. Why Initialization Matters

Weights are not known in advance; they are initialized randomly (small values) and learned from data. All weights set to zero would make every neuron in a layer compute the same output, so they could never learn different features (see `optimizers/initialization`).
