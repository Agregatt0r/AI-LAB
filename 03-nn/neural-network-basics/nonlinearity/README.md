# Why Linear Operations Are Not Enough

A neural network without nonlinear activations is just a **linear model**, no matter how many layers it has.

---

## 1. Stacked Linear Layers Collapse

Take two layers with no activation:

$$\mathbf{h} = \mathbf{W}_1 \mathbf{x} + \mathbf{b}_1, \qquad \hat{y} = \mathbf{W}_2 \mathbf{h} + \mathbf{b}_2$$

Substitute the first into the second:

$$\hat{y} = \underbrace{(\mathbf{W}_2 \mathbf{W}_1)}_{\mathbf{W}'} \mathbf{x} + \underbrace{(\mathbf{W}_2 \mathbf{b}_1 + \mathbf{b}_2)}_{\mathbf{b}'}$$

Two layers are equivalent to one. Depth adds no expressive power without nonlinearity.

---

## 2. The XOR Problem

XOR outputs 1 only when exactly one input is 1:

| $x_1$ | $x_2$ | XOR |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

No single straight line separates the class-0 points $(0,0), (1,1)$ from the class-1 points $(0,1), (1,0)$. A linear classifier can get at most 3 of the 4 points right.

---

## 3. Role of Nonlinear Activations

With a nonlinearity $f$ between layers:

$$\hat{y} = \mathbf{W}_2 f(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$$

Each hidden neuron now draws its own boundary, and the output layer combines them. This lets the network approximate complex functions. The Universal Approximation Theorem states that a sufficiently wide network with one hidden layer and a nonlinear activation can approximate any continuous function on a compact domain.

---

## 4. Why Hidden Layers Matter

- Hidden layers create new feature representations where the problem may become linearly separable.
- Depth allows hierarchical features (e.g., edges → shapes → objects).
- Nonlinearity is what makes depth useful.
