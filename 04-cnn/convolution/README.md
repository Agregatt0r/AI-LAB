# Convolution Operation

A **convolution layer** slides a small learnable filter (kernel) over the input, computes a dot product at each position, and produces a **feature map**. It is the fundamental building block of CNNs.

---

## 🧮 Kernels and Filters

A **kernel** (or filter) is a small tensor of weights: $3 \times 3$ for a single-channel image, or $3 \times 3 \times C_{in}$ for a multi-channel input. The weights are learned by backpropagation. Early in training they often converge to edge, color, or texture detectors.

---

## ✖️ The Operation by Hand

Input $X$ (3×3) and kernel $K$ (2×2):

$$
X = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{pmatrix}, \qquad
K = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}
$$

A **valid** convolution (no padding, stride 1) has output size $(3 - 2 + 1) \times (3 - 2 + 1) = 2 \times 2$.

At each position place $K$ over a $2 \times 2$ window of $X$, multiply element-wise, and sum:

- Position (0,0), window $\begin{pmatrix}1&2\\4&5\end{pmatrix}$: $1\cdot1 + 2\cdot2 + 4\cdot3 + 5\cdot4 = 1 + 4 + 12 + 20 = 37$
- Position (0,1), window $\begin{pmatrix}2&3\\5&6\end{pmatrix}$: $2 + 6 + 15 + 24 = 47$
- Position (1,0), window $\begin{pmatrix}4&5\\7&8\end{pmatrix}$: $4 + 10 + 21 + 32 = 67$
- Position (1,1), window $\begin{pmatrix}5&6\\8&9\end{pmatrix}$: $5 + 12 + 24 + 36 = 77$

$$
Y = \begin{pmatrix} 37 & 47 \\ 67 & 77 \end{pmatrix}
$$

This computation is **cross-correlation** (the kernel is not flipped), which is what CNN frameworks implement. See the next section.

---

## 🔄 Convolution vs Cross-Correlation

Mathematical convolution flips the kernel before sliding it:

$$
(X * K)(i,j) = \sum_{m}\sum_{n} X(i-m, j-n)\,K(m,n)
$$

Cross-correlation does not flip it:

$$
(X \star K)(i,j) = \sum_{m}\sum_{n} X(i+m, j+n)\,K(m,n)
$$

Deep learning frameworks (PyTorch, TensorFlow) implement **cross-correlation** and call it convolution. This is harmless: the kernel weights are learned, so a flipped kernel is just another set of learnable weights. Formally $X * K = X \star \text{flip}(K)$.

With the same example, flipping $K$ to $\begin{pmatrix}4&3\\2&1\end{pmatrix}$ gives:

$$
X * K = \begin{pmatrix} 23 & 33 \\ 53 & 63 \end{pmatrix}
$$

For example, position (0,0): $1\cdot4 + 2\cdot3 + 4\cdot2 + 5\cdot1 = 23$.

---

## 🚶 Stride

**Stride** $S$ is the step size of the sliding window. With stride 2 the window jumps 2 pixels at a time, so the output is roughly half the size.

For the 3×3 input above with a 2×2 kernel and stride 2, the output size is $\lfloor (3-2)/2 \rfloor + 1 = 1$: only position (0,0) fits, because the next window would start at column 2 and would not fit.

---

## 🧱 Padding, Valid and Same Convolution

**Padding** $P$ adds $P$ rows and columns of zeros around the input.

- **Valid** convolution: no padding ($P = 0$). The output shrinks.
- **Same** convolution: padding chosen so that output size equals input size. For stride 1 and odd kernel size $K$, $P = (K-1)/2$.

### Output size formula

For input width (or height) $W$, kernel size $K$, padding $P$, stride $S$:

$$
O = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1
$$

| Input $W$ | $K$ | $P$ | $S$ | Output $O$ | Notes |
|---|---|---|---|---|---|
| 32 | 3 | 1 | 1 | $\lfloor (32-3+2)/1\rfloor+1 = 32$ | same convolution |
| 32 | 3 | 0 | 1 | $\lfloor 29/1\rfloor+1 = 30$ | valid convolution |
| 32 | 3 | 1 | 2 | $\lfloor 31/2\rfloor+1 = 16$ | halved resolution |
| 5 | 3 | 1 | 2 | $\lfloor 4/2\rfloor+1 = 3$ | padded 5×5 input |


---

## 📚 Feature Maps

Applying one kernel to the whole image produces one **feature map**: a 2D grid that shows where the pattern detected by that kernel appears. A layer with $C_{out}$ kernels produces $C_{out}$ feature maps, which together form the output tensor $(C_{out}, H_{out}, W_{out})$.

---

## 🎨 Input and Output Channels

For an input with $C_{in}$ channels (for example RGB, $C_{in} = 3$), each output channel uses a kernel of shape $(C_{in}, K, K)$. Its $C_{in}$ slices are applied to the corresponding input channels and **summed**, then a bias is added:

$$
Y_{o}(i,j) = b_o + \sum_{c=1}^{C_{in}} \sum_{m,n} X_c(i+m, j+n)\, W_{o,c,m,n}
$$

The weight tensor of a `Conv2d` layer therefore has shape $(C_{out}, C_{in}, K, K)$.

---

## 📏 Output Tensor Shape

Input $(N, C_{in}, H, W)$ through `Conv2d(C_in, C_out, K, stride=S, padding=P)` gives:

$$
(N,\ C_{out},\ \lfloor (H - K + 2P)/S \rfloor + 1,\ \lfloor (W - K + 2P)/S \rfloor + 1)
$$

---

## 🔢 Parameters of a Convolutional Layer

Each output channel has its own kernel of size $C_{in} \times K \times K$ plus one bias:

$$
\text{params} = C_{out} \times (C_{in} \times K \times K + 1)
$$

Example: `Conv2d(3, 64, kernel_size=3)` has $64 \times (3\cdot3\cdot3 + 1) = 64 \times 28 = 1{,}792$ parameters.

---

## 🔗 Shared Weights and Local Receptive Fields

1. **Local receptive field**: each output value depends only on a $K \times K$ patch (times $C_{in}$ channels) of the input.
2. **Shared weights**: the same kernel is used at every spatial position.

Compare a dense layer mapping a $32 \times 32 \times 3$ input to a $32 \times 32 \times 64$ output:

- Dense: $3072 \times 65536 + 65536 \approx 2.0 \times 10^8$ parameters.
- `Conv2d(3, 64, 3, padding=1)`: $1{,}792$ parameters.

The convolution is about $10^5$ times smaller, and it encodes translation equivariance: shifting the input shifts the feature map by the same amount.

---

## 📂 Practice

`practice.py` (NumPy, with a PyTorch cross-check):

1. Computes the 2×2 example by hand and prints every multiplication.
2. Implements `conv2d` (cross-correlation) with stride, padding, and multiple channels.
3. Shows that flipping the kernel gives true convolution.
4. Verifies output shapes against the formula.
5. Counts parameters and compares with a dense layer.
6. Applies edge and blur filters to a synthetic image and saves feature maps.
7. Verifies the multi-channel layer against `torch.nn.functional.conv2d`.

```bash
python practice.py
```

