# Dense (Linear) Layer

A **dense** layer, also called a **fully connected** or **linear** layer, applies an affine transformation to its input:

$$\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$$

Each column of $\mathbf{W}$ is the weight vector of one neuron. The layer computes all $d_{\text{out}}$ neurons for all $N$ examples in one matrix multiplication.

---

## 1. Bias Broadcasting

$\mathbf{b}$ has shape $(d_{\text{out}},)$, but $\mathbf{X}\mathbf{W}$ has shape $(N, d_{\text{out}})$. NumPy broadcasts $\mathbf{b}$ by adding it to every row:

$$Z_{ij} = \sum_k X_{ik} W_{kj} + b_j$$

The same bias $b_j$ is added to every example $i$ for neuron $j$.

---

## 2. Initialization

Weights should not all be equal (see `../../optimizers/initialization`). A common choice for ReLU is He initialization: $W \sim \mathcal{N}(0, \frac{2}{d_{\text{in}}})$. Biases are usually initialized to 0.

---

## 3. Manual Example

Input $\mathbf{x} = [1, 2]$, neuron weights $\mathbf{w}_1 = [0.5, -1]$, $\mathbf{w}_2 = [1, 0]$, biases $b = [0.5, -0.5]$:

$$\mathbf{z} = [0.5 \cdot 1 + (-1) \cdot 2 + 0.5,\ 1 \cdot 1 + 0 \cdot 2 - 0.5] = [-1.0,\ 0.5]$$

After ReLU: $\mathbf{a} = [0,\ 0.5]$.

---

## 4. Parameter Count

$$\#\text{params} = d_{\text{in}} \cdot d_{\text{out}} + d_{\text{out}}$$
