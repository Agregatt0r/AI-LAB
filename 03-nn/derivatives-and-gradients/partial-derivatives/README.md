# Partial Derivatives and the Gradient Vector

For a function of several variables $f(x_1, \dots, x_n)$, the **partial derivative** $\frac{\partial f}{\partial x_i}$ is the derivative with respect to one variable, treating all others as constants.

---

## 1. Example

$$f(x, y) = x^2 y + 3y$$

$$\frac{\partial f}{\partial x} = 2xy, \qquad \frac{\partial f}{\partial y} = x^2 + 3$$

At $(x, y) = (2, 1)$: $\frac{\partial f}{\partial x} = 4$, $\frac{\partial f}{\partial y} = 7$.

---

## 2. Gradient Vector

$$\nabla f = \left[\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n}\right]^\top$$

- $\nabla f$ points in the direction of **steepest increase**.
- $-\nabla f$ points in the direction of **steepest decrease**, which is what gradient descent follows.

For the example above at $(2, 1)$: $\nabla f = [4, 7]$.

---

## 3. Neural Network Connection

A network loss depends on every weight $w_{ij}$ and bias $b_j$. Its gradient $\nabla_\theta L$ is a vector with one entry per parameter. Each entry tells us how much that parameter contributes to the loss.
