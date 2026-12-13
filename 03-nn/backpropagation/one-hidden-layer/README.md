# Full Backpropagation: Network with One Hidden Layer

We train a network with one hidden layer on **XOR**, a problem no linear model can solve (see `neural-network-basics/nonlinearity`). Every gradient is derived by hand.

---

## 1. Architecture

$$\mathbf{Z}_1 = \mathbf{X}\mathbf{W}_1 + \mathbf{b}_1, \quad \mathbf{A}_1 = \tanh(\mathbf{Z}_1)$$

$$\mathbf{Z}_2 = \mathbf{A}_1\mathbf{W}_2 + \mathbf{b}_2, \quad \hat{\mathbf{p}} = \sigma(\mathbf{Z}_2)$$

$$L = -\frac{1}{N}\sum_i \big[y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\big]$$

Shapes with $N = 4$, $d_{\text{in}} = 2$, $H = 4$, $d_{\text{out}} = 1$: $\mathbf{X}$ is $(4,2)$, $\mathbf{W}_1$ is $(2,4)$, $\mathbf{W}_2$ is $(4,1)$.

---

## 2. Backward Pass

Start from the output and move back:

$$\frac{\partial L}{\partial \mathbf{Z}_2} = \frac{\hat{\mathbf{p}} - \mathbf{y}}{N} \qquad \text{(sigmoid + BCE, see single-neuron)}$$

$$\frac{\partial L}{\partial \mathbf{W}_2} = \mathbf{A}_1^\top \frac{\partial L}{\partial \mathbf{Z}_2}, \qquad \frac{\partial L}{\partial \mathbf{b}_2} = \sum_{\text{rows}} \frac{\partial L}{\partial \mathbf{Z}_2}$$

$$\frac{\partial L}{\partial \mathbf{A}_1} = \frac{\partial L}{\partial \mathbf{Z}_2}\mathbf{W}_2^\top$$

$$\frac{\partial L}{\partial \mathbf{Z}_1} = \frac{\partial L}{\partial \mathbf{A}_1} \odot (1 - \mathbf{A}_1^2) \qquad \text{(since } \tanh'(z) = 1 - \tanh^2(z)\text{)}$$

$$\frac{\partial L}{\partial \mathbf{W}_1} = \mathbf{X}^\top \frac{\partial L}{\partial \mathbf{Z}_1}, \qquad \frac{\partial L}{\partial \mathbf{b}_1} = \sum_{\text{rows}} \frac{\partial L}{\partial \mathbf{Z}_1}$$

Each step reuses the output of the previous one. This is the essence of backpropagation.

---

## 3. Training Loop

For each epoch: forward → loss → backward → gradient descent update $\theta \leftarrow \theta - \eta \nabla_\theta L$ for $\theta \in \{\mathbf{W}_1, \mathbf{b}_1, \mathbf{W}_2, \mathbf{b}_2\}$.

No autograd or PyTorch is used. The derivatives above are written out explicitly in `practice.py`.

---

## 4. Why XOR?

With $H = 4$ hidden tanh units, the network learns a non-linear boundary that separates $\{(0,1), (1,0)\}$ from $\{(0,0), (1,1)\}$. The loss drops from about $0.69$ to near zero.
