# Training CNNs

Training a CNN follows the same loop as any neural network from `03-nn`: forward pass, loss, backward pass, parameter update. What changes is the structure of the gradients (they are shared across positions) and the set of techniques needed to make the network generalize: Batch Normalization, Dropout, data augmentation, and careful choice of learning rate and batch size.

---

## ➡️ Forward Pass of a CNN

For one image through `Conv → BN → ReLU → Pool → Linear → Softmax`:

1. Convolution: $\mathbf{Z}_1 = \mathbf{W}_1 \star \mathbf{X} + b_1$ (cross-correlation, one output map per output channel).
2. Normalization (optional): $\hat{\mathbf{Z}}_1 = \gamma \dfrac{\mathbf{Z}_1 - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$.
3. Activation: $\mathbf{A}_1 = \text{ReLU}(\hat{\mathbf{Z}}_1) = \max(0, \hat{\mathbf{Z}}_1)$.
4. Pooling: $\mathbf{P}_1 = \text{MaxPool}(\mathbf{A}_1)$.
5. Flatten and linear layer: $\mathbf{z} = \mathbf{W}_2 \,\text{vec}(\mathbf{P}_1) + \mathbf{b}_2$.
6. Softmax and cross-entropy loss: $p_k = \dfrac{e^{z_k}}{\sum_j e^{z_j}}$, $L = -\log p_y$.

**Numerical example** (one input channel, one output channel, bias $b = 0$, stride 1, no padding):

$$
\mathbf{X}=\begin{pmatrix}1&2&0\\0&1&3\\2&1&1\end{pmatrix},\qquad
\mathbf{W}=\begin{pmatrix}1&-1\\0&1\end{pmatrix}
$$

The output is $2 \times 2$. Each entry is the sum of element-wise products:

- (0,0): window $\begin{pmatrix}1&2\\0&1\end{pmatrix}$, $1\cdot1 + 2\cdot(-1) + 0\cdot0 + 1\cdot1 = 0$
- (0,1): window $\begin{pmatrix}2&0\\1&3\end{pmatrix}$, $2\cdot1 + 0\cdot(-1) + 1\cdot0 + 3\cdot1 = 5$
- (1,0): window $\begin{pmatrix}0&1\\2&1\end{pmatrix}$, $0\cdot1 + 1\cdot(-1) + 2\cdot0 + 1\cdot1 = 0$
- (1,1): window $\begin{pmatrix}1&3\\1&1\end{pmatrix}$, $1\cdot1 + 3\cdot(-1) + 1\cdot0 + 1\cdot1 = -1$

$$
\mathbf{Z}=\begin{pmatrix}0&5\\0&-1\end{pmatrix}
\xrightarrow{\text{ReLU}}
\mathbf{A}=\begin{pmatrix}0&5\\0&0\end{pmatrix}
$$

The negative value $-1$ is clipped to zero by ReLU.

---

## ⏪ Backpropagation Through Convolution

Let $\mathbf{G} = \partial L / \partial \mathbf{Z}$ be the upstream gradient at the convolution output. Because the same kernel is applied at every position, each weight receives the sum of its contributions from all positions:

$$
\frac{\partial L}{\partial W_{o,c,m,n}} = \sum_{i,j} G_{o}(i,j)\; X_c(i S + m,\; j S + n)
$$

$$
\frac{\partial L}{\partial b_o} = \sum_{i,j} G_{o}(i,j)
$$

The gradient with respect to the input is a **transposed convolution** of $\mathbf{G}$ with the same kernel. This is what autograd computes for `Conv2d`.

- **Filter gradients**: a filter's update averages over every position where it was applied, so it learns from all locations in the dataset. This is why shared weights are data-efficient.
- **ReLU**: $\partial \text{ReLU}/\partial z = \mathbf{1}[z > 0]$. Positions with negative pre-activation pass **zero** gradient back to the convolution, so their contribution to the kernel is ignored.
- **Max pooling**: the gradient flows only to the position that held the maximum in each window. All other positions get zero.

---

## 🎯 Loss, Optimizers and Initialization

### Cross-Entropy Loss

For logits $\mathbf{z}$ and true class $y$:

$$
L = -\log \frac{e^{z_y}}{\sum_j e^{z_j}} = -z_y + \log \sum_j e^{z_j}
$$

The gradient with respect to the logits is $\partial L / \partial z_k = p_k - \mathbf{1}[k = y]$. `torch.nn.CrossEntropyLoss` takes raw logits, so do not apply softmax first.

### SGD and Adam

- **SGD with momentum**: $v \leftarrow \mu v + g$, $\theta \leftarrow \theta - \eta v$. Often gives the best final accuracy for CNNs with a good schedule.
- **Adam**: keeps running averages of $g$ and $g^2$ and scales each parameter's step. It converges faster early and is less sensitive to the learning rate.

### Weight initialization

Good initialization keeps activation variance roughly constant across layers. **Kaiming (He)** initialization for ReLU uses $W \sim \mathcal{N}(0, \sqrt{2/n_{in}})$ with $n_{in} = C_{in} K^2$. PyTorch's default `Conv2d` initialization is a scaled uniform distribution that works well with ReLU, especially when BatchNorm follows.

### Learning rate and batch size

- Too large a learning rate: loss oscillates or diverges.
- Too small: training is slow and may stop in a poor region.
- Larger batches give less noisy gradients and better hardware use. They usually need a larger learning rate, and can generalize slightly worse.

---

## ⚖️ Batch Normalization

For a mini-batch and each channel $c$, normalize over batch and spatial dimensions:

$$
\mu_c = \frac{1}{NHW}\sum_{n,h,w} x_{n,c,h,w}, \qquad \sigma_c^2 = \frac{1}{NHW}\sum_{n,h,w} (x_{n,c,h,w} - \mu_c)^2
$$

$$
\hat{x} = \frac{x - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}, \qquad y = \gamma_c \hat{x} + \beta_c
$$

Effects: higher learning rates become usable, sensitivity to initialization drops, and there is a mild regularizing effect. At **evaluation time** BN uses running estimates of $\mu$ and $\sigma^2$, so `model.eval()` must be called before inference.

Placement is usually `Conv → BatchNorm → ReLU`. BN has its own shift $\beta$, so the convolution bias is redundant (`bias=False` is common).

---

## 🎲 Dropout

During training each activation is set to zero with probability $p$, and the survivors are scaled by $1/(1-p)$ (inverted dropout) so the expected value is unchanged:

$$
\tilde{a} = \frac{m}{1-p}\, a, \qquad m \sim \text{Bernoulli}(1-p)
$$

At inference, dropout is disabled. Dropout is most useful in the fully connected head. In convolutional layers `Dropout2d` (which drops whole channels) is preferred. Modern CNNs often rely on BN and augmentation instead.

---

## 🔄 Data Augmentation

Augmentation creates new training examples from existing ones with transformations that keep the label:

- **Random crop with padding** (pad 4, crop 32×32): simulates small translations.
- **Horizontal flip**: valid for CIFAR-10 classes, but not for every dataset (a flipped "6" is not always a "6").
- **Color jitter, random erasing**: robustness to lighting and occlusion.

Rules:

1. Augment **only the training split**. Validation and test images use deterministic preprocessing.
2. Choose transforms that preserve the label.
3. Augmentation runs on the fly, so the model sees new variants every epoch.

---

## 📉 Overfitting, Generalization, Learning Curves

- **Overfitting**: training loss keeps decreasing while validation loss starts to increase. The model memorizes training images.
- **Generalization gap**: training accuracy minus validation accuracy.
- **Learning curves**: plot train and validation loss/accuracy per epoch. The gap between the curves is the visual signature of overfitting.

Remedies, in typical order: more data, augmentation, BatchNorm, Dropout, weight decay (L2), a smaller model, early stopping.

---

## 📊 Classification Metrics

From the **confusion matrix** $C_{ij}$ (true class $i$, predicted $j$):

- Precision for class $k$: $P_k = \dfrac{C_{kk}}{\sum_i C_{ik}}$ (of the predicted $k$, how many are correct).
- Recall for class $k$: $R_k = \dfrac{C_{kk}}{\sum_j C_{kj}}$ (of the real $k$, how many were found).
- $F1_k = \dfrac{2 P_k R_k}{P_k + R_k}$.

Accuracy alone hides which classes are confused. The confusion matrix shows, for example, whether cats are predicted as dogs.

---

## 📂 Practice

`practice.py` (PyTorch):

1. Reproduces the numerical forward pass above and checks it against `F.conv2d`.
2. Verifies filter gradients of a convolution against finite differences.
3. Demonstrates the effect of learning rate and batch size on a short training run.
4. Trains a small CNN on a CIFAR-10 subset and logs learning curves.
5. Computes the confusion matrix and per-class precision, recall, and F1.

```bash
python practice.py
```

