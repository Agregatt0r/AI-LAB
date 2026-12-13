# Neural Network Basics

**Neural Networks** are function approximators built from simple computational units called **neurons**. Each neuron computes a weighted sum of its inputs, adds a bias, and passes the result through a nonlinear **activation function**. Stacking these neurons into **layers** and layers into a **network** gives a model that can represent very complex relationships.

This folder covers the vocabulary and the core mechanism of neural networks before any training math is introduced.

Each subfolder has:
- `README.md` — theory, intuition, and formulas
- `practice.py` — NumPy exercises implemented from first principles

---

## 🗺️ Roadmap & Modules

| # | Submodule | Core Focus | Why it matters in ML |
|---|---|---|---|
| 1 | **[ANN Overview](ann-overview/README.md)** | What an Artificial Neural Network is; Classical ML vs Deep Learning | Sets the mental model: learned features instead of hand-crafted ones. |
| 2 | **[Neuron](neuron/README.md)** | Inputs, weights, bias, weighted sum $z = \mathbf{w}^\top\mathbf{x} + b$ | The smallest computational unit used everywhere in deep learning. |
| 3 | **[Architecture](architecture/README.md)** | Input, hidden, and output layers | Describes how information flows through a network. |
| 4 | **[Nonlinearity](nonlinearity/README.md)** | Why one linear operation is insufficient; role of hidden layers | Explains why activation functions are essential. |
| 5 | **[Training Loop](training-loop/README.md)** | Prediction → loss → gradients → weight updates | The cycle that every neural network follows during learning. |

---

## 📂 Directory Structure

```
neural-network-basics/
├── ann-overview        # ANN definition, classical ML vs Deep Learning, biological analogy
├── neuron              # Weights, bias, weighted sum, single neuron implementation
├── architecture        # Input, hidden, output layers and forward flow
├── nonlinearity        # Linear collapse and XOR
└── training-loop       # One full learning step on a single neuron
```

---

## 🔗 The Neural Network Learning Cycle

```mermaid
flowchart LR
    X["Input x"] --> F["Forward pass: z = wx + b, a = f(z)"]
    F --> P["Prediction ŷ"]
    P --> L["Loss L(ŷ, y)"]
    L --> G["Gradients ∂L/∂w, ∂L/∂b"]
    G --> U["Update w ← w − η ∂L/∂w"]
    U --> F
```
