# Pooling and CNN Components

A convolutional network is not only convolutions. Pooling reduces spatial resolution, nonlinearities make the network expressive, and a classifier head turns the extracted features into class probabilities. This module explains each component and how their shapes change from input to prediction.

---

## 🧊 Pooling

Pooling slides a window over each feature map and replaces the window with a single number. It has **no learnable weights**.

### Max Pooling

$$
Y(i,j) = \max_{(m,n) \in \text{window}} X(i \cdot S + m,\; j \cdot S + n)
$$

Example, $2 \times 2$ window, stride 2:

$$
X = \begin{pmatrix} 1 & 3 & 2 & 0 \\ 5 & 6 & 1 & 2 \\ 7 & 2 & 9 & 4 \\ 0 & 1 & 3 & 8 \end{pmatrix}
\quad\Longrightarrow\quad
Y = \begin{pmatrix} \max(1,3,5,6) & \max(2,0,1,2) \\ \max(7,2,0,1) & \max(9,4,3,8) \end{pmatrix}
= \begin{pmatrix} 6 & 2 \\ 7 & 9 \end{pmatrix}
$$

Max pooling keeps the strongest activation in each window. It is **invariant to small shifts** inside the window, which is why it helps with translation.

### Average Pooling

$$
Y(i,j) = \frac{1}{K^2} \sum_{(m,n) \in \text{window}} X(i \cdot S + m,\; j \cdot S + n)
$$

Same input, average pooling:

$$
Y = \begin{pmatrix} \frac{1+3+5+6}{4} & \frac{2+0+1+2}{4} \\ \frac{7+2+0+1}{4} & \frac{9+4+3+8}{4} \end{pmatrix}
= \begin{pmatrix} 3.75 & 1.25 \\ 2.5 & 6.0 \end{pmatrix}
$$

Average pooling keeps a summary of the whole region. Modern CNNs often use **global average pooling** (one value per channel) before the classifier.

### Window and stride

- Output size for pooling uses the same formula as convolution: $O = \lfloor (W - K + 2P)/S \rfloor + 1$.
- The default stride of `MaxPool2d(2)` equals the window size, so $2 \times 2$ windows do not overlap and the resolution is halved.

### Downsampling and feature extraction

Downsampling reduces the number of spatial positions, so deeper layers process fewer values and see larger parts of the image. Each stage typically doubles the channel count while halving the resolution, trading spatial detail for semantic features.

---

## 🧱 Convolution vs Pooling

| | Convolution | Pooling |
|---|---|---|
| Learnable weights | Yes | No |
| Mixes channels | Yes (sums over $C_{in}$) | No (acts per channel) |
| Typical role | Detect patterns | Reduce resolution, add tolerance to small shifts |
| Output channels | Chosen by `out_channels` | Same as input |

Strided convolution (`stride=2`) can replace pooling. Both reduce resolution; the difference is whether the reduction is learned.

---

## 🔍 Receptive Field

The **receptive field** of a neuron is the region of the input image that affects its value.

For a stack of layers with kernel $K_l$ and stride $S_l$, the receptive field grows as:

$$
RF_l = RF_{l-1} + (K_l - 1)\cdot \prod_{i<l} S_i
$$

Example: three $3 \times 3$ convolutions with stride 1 give $RF = 1 + 2 + 2 + 2 = 7$. Add a $2\times2$ max pool (stride 2) after the first conv, and the next $3\times3$ conv adds $2 \cdot 2 = 4$ instead of $2$, so the receptive field grows much faster with downsampling.

Deeper neurons see larger parts of the image, which is why depth is needed for recognizing objects instead of textures.

---

## 🔁 Several Convolutional Layers in a Row

Two stacked $3 \times 3$ convolutions cover a $5 \times 5$ receptive field with $2 \cdot 9 = 18$ weights per channel pair, instead of $25$ for a single $5\times5$ kernel. Stacking also inserts an extra nonlinearity between the two. This idea is central to VGG (module 05).

---

## 🧭 Padding in Convolutional Layers

Padding keeps the spatial size under control. For a $32 \times 32$ image with `Conv2d(k=3, padding=1)`, the output stays $32 \times 32$, so the pooling layer decides when resolution is reduced. Without padding, borders are used less often and each layer shrinks the image by $K-1$ pixels.

---

## 🧷 Flatten, Fully Connected Layers, Softmax

1. **Flatten** reshapes $(C, H, W)$ into a vector of length $C \cdot H \cdot W$.
2. **Fully connected** layers combine these features into class scores (logits) $\mathbf{z} \in \mathbb{R}^{K}$.
3. **Softmax** converts logits into probabilities:

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad \sum_k p_k = 1
$$

Example with logits $(2.0, 1.0, 0.1)$: $e^{2} = 7.39$, $e^{1} = 2.72$, $e^{0.1} = 1.11$, sum $= 11.22$, probabilities $= (0.659,\ 0.242,\ 0.099)$.

Global average pooling can replace flatten + large dense layers, reducing parameters.

---

## 🗺️ From Image to Prediction

For a $3 \times 32 \times 32$ input, one possible CNN:

| Stage | Layer | Output shape |
|---|---|---|
| Input | RGB image | $(3, 32, 32)$ |
| Block 1 | Conv 3→32, $3\times3$, pad 1 + ReLU | $(32, 32, 32)$ |
| | MaxPool $2\times2$ | $(32, 16, 16)$ |
| Block 2 | Conv 32→64, $3\times3$, pad 1 + ReLU | $(64, 16, 16)$ |
| | MaxPool $2\times2$ | $(64, 8, 8)$ |
| Head | Flatten | $(4096)$ |
| | Linear 4096→10 | $(10)$ |
| | Softmax | $(10)$ probabilities |

What the layers can extract at each level:

- **Early layers** (small receptive fields): edges, color blobs, simple textures.
- **Middle layers**: corners, repeated textures, parts such as wheels or eyes.
- **Deep layers** (large receptive fields): object-level shapes and category-specific patterns.

---

## 📂 Practice

`practice.py` implements max and average pooling in NumPy, traces shapes through a full CNN in PyTorch, counts parameters, computes receptive fields, and visualizes feature maps at several depths of a trained or randomly initialized network.

```bash
python practice.py
```
