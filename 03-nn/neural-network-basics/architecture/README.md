# Neural Network Architecture

A neural network is organized into **layers**. Information flows from the **input layer**, through one or more **hidden layers**, to the **output layer**.

```
Input layer       Hidden layer       Output layer
   x1 ──────────▶  h1  ──┐
                          ├─────▶   ŷ
   x2 ──────────▶  h2  ──┘
   x3 ──────────▶  h3
```

---

## 1. Layers

| Layer | Role | Shape (for one example) |
|---|---|---|
| **Input** | Holds raw features; no computation | $\mathbf{x} \in \mathbb{R}^{n_0}$ |
| **Hidden** | Learns intermediate representations | $\mathbf{h} \in \mathbb{R}^{n_l}$ |
| **Output** | Produces the final prediction | $\hat{y} \in \mathbb{R}^{n_L}$ |

- **Depth**: the number of layers with learnable parameters.
- **Width**: the number of neurons in a layer.
- A network with **no** hidden layer is a single-layer model (e.g., logistic regression).

---

## 2. Fully Connected (Dense) Layer

Every neuron in layer $l$ receives every output from layer $l-1$:

$$\mathbf{a}^{(l)} = f\left(\mathbf{W}^{(l)} \mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}\right)$$

- $\mathbf{W}^{(l)} \in \mathbb{R}^{n_l \times n_{l-1}}$: weight matrix
- $\mathbf{b}^{(l)} \in \mathbb{R}^{n_l}$: bias vector
- $f$: activation function

---

## 3. Parameter Count

For a dense layer with $n_{\text{in}}$ inputs and $n_{\text{out}}$ outputs:

$$\#\text{params} = n_{\text{in}} \cdot n_{\text{out}} + n_{\text{out}}$$

Example: a 3 → 4 → 1 network has $(3 \cdot 4 + 4) + (4 \cdot 1 + 1) = 16 + 5 = 21$ parameters.

---

## 4. Why Hidden Layers?

Hidden layers let the network build intermediate features that are more useful for the final output than the raw inputs. In the XOR problem (see `nonlinearity`), one hidden layer makes the problem solvable.
