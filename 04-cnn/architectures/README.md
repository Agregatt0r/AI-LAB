# CNN Architecture Evolution

The goal of this module is not a list of models, but the **problem each architecture tried to solve**. Each step in history answered a limitation of the previous one. Understanding these problems is what makes modern CNN design readable.

| Model | Year | Problem it addressed | Key idea |
|---|---|---|---|
| LeNet-5 | 1998 | Recognizing handwritten digits with few parameters | Conv + pooling + fully connected stack |
| AlexNet | 2012 | Learning from large data on hard vision tasks | Deeper net, ReLU, dropout, GPUs, augmentation |
| VGG | 2014 | Choosing kernel sizes and depth systematically | Stacks of small $3\times3$ convolutions |
| ResNet | 2015 | Training very deep networks at all | Residual (skip) connections |

---

## 🧾 LeNet-5 (LeCun et al., 1998)

**Task**: handwritten digit recognition (MNIST, 32×32 grayscale).

```
Input 1x32x32
C1: conv 5x5, 6 maps        -> 6x28x28
S2: avg pool 2x2            -> 6x14x14
C3: conv 5x5, 16 maps       -> 16x10x10
S4: avg pool 2x2            -> 16x5x5
C5: conv 5x5, 120 maps      -> 120x1x1
F6: fully connected 84      -> 84
Output: fully connected 10  -> 10 (softmax)
```

**Contribution**: local receptive fields, shared weights, and subsampling made training possible with far fewer parameters than an MLP, and showed that gradient-based learning works end to end on images.

**Limitation**: with tanh activations, small datasets, and CPUs, it could not scale to natural color images.

---

## 🚀 AlexNet (Krizhevsky et al., 2012)

**Task**: ImageNet (1.2M images, 1000 classes). It won ILSVRC 2012 by a large margin.

Key changes compared to LeNet:

- **Depth and width**: 5 convolutional and 3 fully connected layers, about 60M parameters.
- **ReLU** instead of tanh/sigmoid: gradients do not saturate for positive inputs, so deep nets train faster.
- **Dropout** in the fully connected layers to reduce overfitting.
- **GPU training**: the network was split across two GPUs. Computation became an enabling factor.
- **Data augmentation**: random crops, horizontal flips, and PCA-based color changes to multiply the data.
- **Local response normalization** (later replaced by BatchNorm in most models).

**Lesson**: large datasets, computational resources, and regularization together made deep CNNs work. Each factor was necessary.

---

## 🧱 VGG (Simonyan & Zisserman, 2014)

**Question**: does depth alone improve accuracy when all kernels are small?

VGG-16 uses only $3\times3$ convolutions (stride 1, padding 1) and $2\times2$ max pooling (stride 2):

```
[conv3-64] x2, pool
[conv3-128] x2, pool
[conv3-256] x3, pool
[conv3-512] x3, pool
[conv3-512] x3, pool
FC-4096, FC-4096, FC-1000, softmax
```

### Why stacks of $3\times3$ kernels?

Two $3\times3$ layers have a $5\times5$ receptive field, and three have a $7\times7$ receptive field. Compare weights per channel pair $C \to C$:

- One $7\times7$ conv: $49 C^2$ weights.
- Three $3\times3$ convs: $3 \cdot 9 C^2 = 27 C^2$ weights, about 45% fewer.
- Three $3\times3$ convs also contain three ReLU nonlinearities instead of one.

### Trade-off

VGG is simple and easy to read, but expensive: VGG-16 has about 138M parameters, about 102M of them in the first fully connected layer. Its convolutional part is also costly in FLOPs. Modern designs replace the large FC layers with global average pooling.

---

## 🔗 ResNet (He et al., 2015)

**Problem: the degradation problem.** Plain networks got *worse* as depth increased, even on training error. A 56-layer plain CNN had higher training error than a 20-layer one. This is not overfitting: the optimizer could not find a good solution in the deeper space.

### Residual connection

Instead of learning a mapping $H(x)$ directly, a residual block learns the residual $F(x) = H(x) - x$:

$$
y = F(x, \{W_i\}) + x
$$

If the best behavior is close to identity, the block only needs to push $F$ towards zero, which is easy: the default is "pass the input through".

### Why identity shortcuts help gradients

For $y = F(x) + x$, the chain rule gives

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\left(\frac{\partial F}{\partial x} + I\right)
$$

The identity term $I$ gives the gradient a direct path back to earlier layers, even when $\partial F / \partial x$ is small. Without it, the product of many small Jacobians vanishes (see `03-nn/backpropagation/vanishing-exploding`).

### Basic residual block (ResNet-18/34)

```
x ──┬── conv3x3 → BN → ReLU → conv3x3 → BN ──(+)── ReLU → y
    │                                          ▲
    └──────────── identity shortcut ───────────┘
```

When the number of channels or the stride changes, the shortcut uses a $1\times1$ convolution with the same stride (a projection) so the shapes match.

### Bottleneck block (ResNet-50/101/152)

$1\times1$ (reduce channels) → $3\times3$ → $1\times1$ (expand channels, ×4). This keeps the cost of very deep networks manageable.

### ResNet-18 structure (ImageNet version)

| Stage | Output (224 input) | Blocks | Channels |
|---|---|---|---|
| conv1 | 112×112 | 7×7 conv, stride 2 + max pool | 64 |
| layer1 | 56×56 | 2 basic blocks | 64 |
| layer2 | 28×28 | 2 basic blocks (first has stride 2) | 128 |
| layer3 | 14×14 | 2 basic blocks (first has stride 2) | 256 |
| layer4 | 7×7 | 2 basic blocks (first has stride 2) | 512 |
| head | 1×1 | global average pool + FC | classes |

ResNet-18 has about 11.7M parameters on ImageNet. ResNet-34 uses the same block with more repetitions (3-4-6-3). ResNet-50 and deeper use bottlenecks.

### Adapting ResNet-18 to CIFAR-10 (32×32)

The ImageNet stem (7×7 stride-2 conv plus max pool) reduces a 32×32 image to 8×8 before the first residual stage, discarding most spatial detail. For CIFAR-10 we use:

- a $3\times3$ conv with stride 1 as the first layer,
- no max pooling in the stem.

Then the feature maps are $32 \to 16 \to 8 \to 4$ across the four stages.

---

## 📊 Comparing the Key Changes

| Change | Problem solved | Mechanism |
|---|---|---|
| Small $3\times3$ kernels (VGG) | Large kernels cost many parameters | Same receptive field with more nonlinearities |
| ReLU (AlexNet) | Saturating sigmoid/tanh slow training | Non-saturating positive part |
| Dropout (AlexNet) | Overfitting in large FC layers | Random unit removal during training |
| Data augmentation (AlexNet) | Limited data | Label-preserving transformations |
| Residual connections (ResNet) | Degradation in deep plain nets | Identity path for gradients and easy identity mapping |
| BatchNorm (after AlexNet) | Unstable deep training | Normalizes activations per channel |

---

## 📂 Practice

`practice.py` (PyTorch):

1. Builds LeNet-5, a VGG-style block, and a basic residual block.
2. Prints the output shape and parameter count of each stage.
3. Compares one $7\times7$ conv with three $3\times3$ convs (receptive field and parameters).
4. Verifies that the residual block's gradient contains the identity term.
5. Builds ResNet-18 for CIFAR-10 (stride-1 stem, no max pool) and prints its structure.

```bash
python practice.py
```
