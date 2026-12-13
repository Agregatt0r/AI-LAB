# Choosing an Activation Function

There is no single best activation. The choice depends on **where** the neuron sits in the network and **what task** the network solves.

---

## 1. Hidden Layers

| Activation | Recommendation | Reason |
|---|---|---|
| ReLU | Default choice | Simple, fast, no saturation for $z > 0$ |
| Leaky ReLU / ELU | If many neurons die | Keeps a nonzero gradient for $z < 0$ |
| Tanh | Small networks, zero-centered data | Bounded, zero-centered |
| Sigmoid | Generally avoid in hidden layers | Saturation and non-zero-centered outputs slow training |

---

## 2. Output Layer

| Task | Output activation | Loss |
|---|---|---|
| Regression ($y \in \mathbb{R}$) | Identity (none) | MSE |
| Binary classification | Sigmoid | Binary cross-entropy |
| Multiclass classification | Softmax | Categorical cross-entropy |
| Multi-label classification | Sigmoid per class | Binary cross-entropy per class |
| Bounded regression (e.g. pixels in $[0, 1]$) | Sigmoid | MSE or BCE |

---

## 3. Rules of Thumb

1. Start with **ReLU** in hidden layers.
2. Match the **output activation** to the target type (see table above).
3. If training stalls with many zero activations, try **Leaky ReLU**.
4. Avoid deep stacks of sigmoid or tanh because of vanishing gradients (see `derivatives-and-saturation`).
5. Use **He initialization** with ReLU and **Xavier/Glorot** with tanh or sigmoid (see `optimizers/initialization`).
