# Forward Propagation

**Forward propagation** is the process of computing a network's output from its input, layer by layer. For each layer we compute a linear transformation of the previous activations, then apply an activation function:

$$\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}, \qquad \mathbf{A} = f(\mathbf{Z})$$

Every prediction, during training and inference, is a forward pass. Backpropagation (see `../backpropagation`) reuses the same intermediate values.

---

## 📂 Directory Structure

```
forward-propagation/
├── vectors-and-matrices    # Data as vectors/matrices, matmul, shapes
├── dense-layer             # Z = XW + b, bias broadcasting, batch processing
└── multilayer-forward      # Arbitrary-depth networks, shape tracing
```

---

## 📐 Conventions Used Here

- A **batch** $\mathbf{X}$ has shape $(N, d_{\text{in}})$: $N$ examples, each a row of $d_{\text{in}}$ features.
- Weights of a dense layer have shape $(d_{\text{in}}, d_{\text{out}})$, so $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$ has shape $(N, d_{\text{out}})$.
- The bias $\mathbf{b}$ has shape $(d_{\text{out}},)$ and is **broadcast** across all rows.

Note: `neural-network-basics/architecture` stores weights as $(d_{\text{out}}, d_{\text{in}})$ and uses $\mathbf{X}\mathbf{W}^\top$. Both conventions are equivalent; this module uses the $\mathbf{X}\mathbf{W}$ form because it matches the formula above.

---

## 🔗 Forward Pass Shape Flow

```
X (N, d0) ──[W1 (d0, d1), b1 (d1)]──▶ Z1 (N, d1) ──f──▶ A1 (N, d1)
                                                          │
A1 (N, d1) ──[W2 (d1, d2), b2 (d2)]──▶ Z2 (N, d2) ──f──▶ A2 (N, d2) = ŷ
```
