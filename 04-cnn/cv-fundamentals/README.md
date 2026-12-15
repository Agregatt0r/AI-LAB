# Computer Vision Fundamentals

**Computer Vision (CV)** is the field that teaches computers to extract information from images and video. For a computer, an image is not "a cat": it is a numerical array. Every CV model starts from that array, so understanding its shape, value range, and layout is the first step.

---

## 🖼️ How a Computer Represents an Image

A digital image is a grid of **pixels**. Each pixel stores intensity values:

- **Grayscale** image: one channel, shape `(H, W)` or `(H, W, 1)`. Each value is the brightness, for example `0` (black) to `255` (white) for `uint8`.
- **RGB** image: three channels (red, green, blue), shape `(H, W, 3)`. Each pixel is a color mixture.

Example: a 2×2 RGB image is a tensor of 2 × 2 × 3 = 12 numbers.

$$
\text{pixel}(0,0) = (R, G, B) = (255, 0, 0) \quad\Rightarrow\quad \text{pure red}
$$

### Conversion to grayscale (ITU-R BT.601)

$$
Y = 0.299\,R + 0.587\,G + 0.114\,B
$$

Example: pixel `(R, G, B) = (200, 100, 50)` gives `Y = 0.299·200 + 0.587·100 + 0.114·50 = 59.8 + 58.7 + 5.7 = 124.2`.

---

## 📐 Image Tensors: Height, Width, Channels

A batch of images is a 4D tensor. Two layouts are common:

| Library | Layout | Example shape for 64 CIFAR-10 images |
|---|---|---|
| NumPy, Matplotlib, PIL | `(N, H, W, C)` channels last | `(64, 32, 32, 3)` |
| PyTorch | `(N, C, H, W)` channels first | `(64, 3, 32, 32)` |

Conversion between them: `np.transpose(x, (0, 3, 1, 2))` or `x.permute(0, 3, 1, 2)` in PyTorch.

A single CIFAR-10 image has `3 × 32 × 32 = 3072` values. Flattened into a vector, it becomes an input vector of length 3072 for an MLP.

---

## 🎚️ Normalization of Pixel Values

Raw pixels are integers in `[0, 255]`. Neural networks train more stably when inputs are small and centered.

1. **Scale to [0, 1]**: $x' = x / 255$.
2. **Standardize per channel**: $x'' = (x' - \mu_c) / \sigma_c$, where $\mu_c$ and $\sigma_c$ are the channel mean and standard deviation of the training set.

For CIFAR-10 the commonly used statistics are $\mu = (0.4914, 0.4822, 0.4465)$ and $\sigma = (0.2470, 0.2435, 0.2616)$.

**Important:** $\mu$ and $\sigma$ must be computed on the **training split only** and reused for validation, test, and inference. Otherwise information leaks from the test set.

---

## 🏷️ Image Classification

Given an image $x$, a classifier produces a probability for each of $K$ classes: $p(y = k \mid x)$. For CIFAR-10, $K = 10$ (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

The predicted class is $\hat{y} = \arg\max_k p(y = k \mid x)$.

---

## 🧱 MLP vs CNN

| | MLP (fully connected) | CNN |
|---|---|---|
| Input | Flattened vector | Image tensor kept as `(C, H, W)` |
| Connections | Every input connects to every neuron | Each neuron sees a small local patch |
| Weights | Separate weight for every pixel position | One small kernel shared across positions |
| Spatial structure | Lost after flatten | Preserved |

### Why dense layers scale badly

Take a hidden layer with 1000 units:

- CIFAR-10 (32×32×3 = 3072 inputs): $3072 \times 1000 + 1000 = 3{,}073{,}000$ parameters.
- A 224×224×3 ImageNet image (150,528 inputs): $150{,}528 \times 1000 + 1000 \approx 1.5 \times 10^8$ parameters in **one** layer.

The parameter count grows with the image size, and every pixel position has its own weights. The network must learn the same "edge detector" separately for every location.

---

## 🔍 Spatial Structure and Local Patterns

Natural images have two strong properties:

1. **Locality**: nearby pixels are strongly correlated. An edge is defined by a small neighborhood, not by pixels across the whole image.
2. **Translation invariance (of content)**: a cat in the top-left corner is still a cat in the bottom-right corner. The same pattern can appear anywhere.

CNNs encode both assumptions into the architecture.

### Translation equivariance

A function $f$ is **translation equivariant** if shifting the input shifts the output by the same amount: $f(T_\tau x) = T_\tau f(x)$. A convolution with shared weights has this property. If an edge moves 3 pixels to the right, the feature map response moves 3 pixels to the right.

Pooling and the final classifier then make the prediction approximately **invariant** to small shifts.

### Local receptive fields

Each output neuron of a convolution looks only at a small window of the input, the **receptive field**. A 3×3 kernel has a 3×3 receptive field in the first layer. Stacking layers enlarges the receptive field of deeper neurons (covered in the pooling module).

---

## 🛠️ The Computer Vision Pipeline

```mermaid
flowchart LR
    A["Raw data<br/>(files, camera)"] --> B["Inspect<br/>(shapes, labels, corrupted files)"]
    B --> C["Split<br/>train / val / test"]
    C --> D["Preprocess<br/>scale, normalize, resize"]
    D --> E["Augment<br/>(train only)"]
    E --> F["Model<br/>MLP / CNN"]
    F --> G["Loss + optimizer<br/>training loop"]
    G --> H["Evaluate<br/>accuracy, confusion matrix"]
    H --> I["Deploy<br/>inference on new images"]
```

Each stage can fail silently. Typical problems found by visual inspection: wrong labels, duplicated images, all-black or all-white images, class imbalance, and different image sizes in one batch.

---

## 📂 Practice

`practice.py` covers:

1. Creating a synthetic RGB image and reading individual pixels.
2. Converting RGB to grayscale and back to tensors.
3. Normalizing values and changing layout (HWC ↔ CHW).
4. Flattening an image into a vector for an MLP and comparing parameter counts.
5. Loading CIFAR-10 (only with `--cifar`), printing class counts, pixel statistics, and flagging suspicious images.

```bash
python practice.py              # synthetic image, tensor shapes, plots
python practice.py --cifar      # also downloads CIFAR-10 and checks the dataset
```
