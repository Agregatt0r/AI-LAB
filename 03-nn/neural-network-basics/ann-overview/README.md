# Artificial Neural Network (ANN)

An **Artificial Neural Network (ANN)** is a computational model made of connected units (neurons) organized in layers. Each connection has a numerical **weight**, and each neuron applies a simple computation to its inputs. By adjusting the weights from data, the network learns a mapping from inputs $\mathbf{x}$ to outputs $\hat{y}$:

$$\hat{y} = f_\theta(\mathbf{x})$$

where $\theta$ denotes all weights and biases of the network.

---

## 1. Classical Machine Learning vs Deep Learning

| Aspect | Classical ML | Deep Learning |
|---|---|---|
| Feature engineering | Mostly manual (domain experts design features) | Features are learned automatically from raw data |
| Model structure | Linear models, trees, SVMs, KNN, etc. | Many stacked layers of neurons |
| Data requirements | Works well on small/medium tabular data | Usually needs large datasets |
| Compute | Often CPU-friendly | Typically GPU-accelerated |
| Interpretability | Often higher (coefficients, tree splits) | Lower (distributed representations) |
| Example | Logistic regression on hand-picked features | CNN learning edges → textures → objects from pixels |

**Key idea:** Deep Learning is a subset of ML that uses neural networks with multiple hidden layers to learn hierarchical representations.

---

## 2. Biological Neuron (Historical Analogy)

A biological neuron receives electrical signals through **dendrites**, integrates them in the **soma** (cell body), and sends an output through the **axon** if the accumulated signal exceeds a threshold.

| Biological neuron | Artificial neuron |
|---|---|
| Dendrites (input signals) | Inputs $x_i$ |
| Synaptic strength | Weights $w_i$ |
| Integration in soma | Weighted sum $z = \sum_i w_i x_i + b$ |
| Firing threshold | Activation function $a = f(z)$ |
| Axon output | Output $a$ passed to next layer |

The analogy is historically motivated (McCulloch & Pitts, 1943; Rosenblatt's Perceptron, 1958), but modern artificial neurons are **mathematical computation models**, not biological simulations.

---

## 3. Mathematical Neuron (Computational Model)

$$z = \sum_{i=1}^{n} w_i x_i + b = \mathbf{w}^\top \mathbf{x} + b, \qquad a = f(z)$$

- $\mathbf{x} \in \mathbb{R}^n$: input vector
- $\mathbf{w} \in \mathbb{R}^n$: weight vector
- $b \in \mathbb{R}$: bias
- $f$: activation function
- $a$: output (activation)

---

## 4. Example

For a neuron with $\mathbf{x} = [1, 2]$, $\mathbf{w} = [0.5, -1]$, $b = 0.5$ and step activation:

$$z = 0.5 \cdot 1 + (-1) \cdot 2 + 0.5 = -1.0 \implies a = 0$$

See `practice.py` for an AND-gate neuron built with fixed weights.
