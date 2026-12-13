# Chain Rule

The **chain rule** computes the derivative of a composition of functions. If $y = f(u)$ and $u = g(x)$, then:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

Backpropagation is the chain rule applied repeatedly through the layers of a network.

---

## 1. Example

$$y = (3x + 1)^2$$

Let $u = 3x + 1$, so $y = u^2$:

$$\frac{dy}{du} = 2u, \qquad \frac{du}{dx} = 3 \quad\Rightarrow\quad \frac{dy}{dx} = 2u \cdot 3 = 6(3x+1)$$

At $x = 1$: $u = 4$, $\frac{dy}{dx} = 24$.

---

## 2. Chain Rule for Neural Networks

For a neuron with $z = wx + b$, $a = \sigma(z)$, and $L = \frac{1}{2}(a - y)^2$:

$$\frac{\partial L}{\partial w} = \underbrace{\frac{\partial L}{\partial a}}_{a - y} \cdot \underbrace{\frac{\partial a}{\partial z}}_{\sigma'(z)} \cdot \underbrace{\frac{\partial z}{\partial w}}_{x}$$

Each factor is a **local** derivative that is easy to compute. The chain rule multiplies them.

---

## 3. Multiple Paths

If a variable influences the output through several paths, the derivatives of those paths are **summed**. Backpropagation relies on this rule when a neuron feeds several neurons in the next layer.
