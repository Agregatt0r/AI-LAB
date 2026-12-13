# Backpropagation

**Backpropagation** is the algorithm that computes the gradient of the loss with respect to every weight and bias in a neural network. It applies the chain rule backwards, from the output layer to the input layer, reusing intermediate values from the forward pass.

Forward propagation answers *"what does the network predict?"*. Backpropagation answers *"how should every parameter change to reduce the loss?"*.

---

## 📂 Directory Structure

```
backpropagation/
├── single-neuron        # Backprop for one sigmoid neuron with BCE
├── dense-layer          # backward() for a Linear layer: dW, db, dX
├── one-hidden-layer     # Full training loop on XOR, written by hand
├── gradient-checking    # Analytical vs finite-difference gradients for a whole network
└── vanishing-exploding  # Gradient norms across depth
```

---

## 🔁 The Backward Recipe

For a dense layer $\mathbf{Z} = \mathbf{A}_{\text{prev}}\mathbf{W} + \mathbf{b}$, $\mathbf{A} = f(\mathbf{Z})$, given $\frac{\partial L}{\partial \mathbf{A}}$ from the next layer:

$$\frac{\partial L}{\partial \mathbf{Z}} = \frac{\partial L}{\partial \mathbf{A}} \odot f'(\mathbf{Z})$$

$$\frac{\partial L}{\partial \mathbf{W}} = \mathbf{A}_{\text{prev}}^\top \frac{\partial L}{\partial \mathbf{Z}}, \qquad \frac{\partial L}{\partial \mathbf{b}} = \sum_{\text{rows}} \frac{\partial L}{\partial \mathbf{Z}}$$

$$\frac{\partial L}{\partial \mathbf{A}_{\text{prev}}} = \frac{\partial L}{\partial \mathbf{Z}} \mathbf{W}^\top$$

The last line passes the gradient to the previous layer. This is the "backward" part of the algorithm.

---

## 🧭 Forward vs Backward

| | Forward propagation | Backpropagation |
|---|---|---|
| Direction | Input → output | Output → input |
| Computes | Activations and loss | Gradients of the loss |
| Needs | Parameters | Cached activations from forward pass |
| Cost | One pass | About the same cost as one forward pass |

---

## 🔗 Relation to the Training Loop

```mermaid
flowchart LR
    F["Forward: store Z, A"] --> L["Loss L"]
    L --> B["Backward: dL/dZ, dL/dW, dL/db"]
    B --> U["Update: θ ← θ − η ∇θ L"]
    U --> F
```
