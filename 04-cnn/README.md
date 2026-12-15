# 04-cnn: Convolutional Neural Networks from First Principles

Convolutional Neural Networks (CNNs) are the standard architecture for images. They exploit the spatial structure of pixels: local patterns (edges, textures, parts) are detected by small filters that slide over the image and share their weights across all positions.

This directory contains theory notes and practice exercises covering how CNNs work, how they are trained in PyTorch, and how the main architectures (LeNet, AlexNet, VGG, ResNet) solved the problems of their time. It builds on `03-nn` (forward/backward propagation, optimizers, regularization).

Each topic folder contains `README.md` (theory) and `practice.py` (runnable with `python practice.py`). `practice.py` uses NumPy where the goal is to understand an operation from scratch, and PyTorch where the goal is to train or inspect a real network.

The main deliverable of this phase is the **[Image Classifier](image-classifier/README.md)** project (CIFAR-10: MLP vs CNN vs ResNet, error analysis, FastAPI + React deployment).

---

## 🗺️ Roadmap & Modules

| # | Module | Core Focus | Why it matters in Computer Vision |
|---|---|---|---|
| 1 | **[CV Fundamentals](cv-fundamentals/README.md)** | Pixels, channels, tensors, normalization, MLP vs CNN | Images are tensors; a dense layer ignores their spatial structure and scales badly. |
| 2 | **[Convolution](convolution/README.md)** | Kernels, stride, padding, feature maps, parameter sharing | Convolution is the local, shared-weight operation at the core of every CNN. |
| 3 | **[Pooling & CNN Components](pooling-and-cnn-components/README.md)** | Max/avg pooling, receptive fields, flatten, softmax head | Pooling downsamples; stacking layers grows the receptive field. |
| 4 | **[Training CNNs](training-cnn/README.md)** | Backprop through conv, CE loss, BatchNorm, Dropout, augmentation | Shows how a CNN is actually trained and why it overfits. |
| 5 | **[Architecture Evolution](architectures/README.md)** | LeNet, AlexNet, VGG, ResNet, residual blocks | Each architecture solves a specific limitation of the previous one. |
| 6 | **[Image Classifier (Project 3)](image-classifier/README.md)** | Full pipeline on CIFAR-10, deployment | Puts everything together and measures it honestly. |

---

## 📂 Directory Structure

```
04-cnn/
├── cv-fundamentals/              # Images as tensors, preprocessing, dataset checks
├── convolution/                  # Convolution by hand, stride, padding, shapes, params
├── pooling-and-cnn-components/   # Pooling, receptive fields, CNN forward trace
├── training-cnn/                 # PyTorch training, regularization, error analysis basics
├── architectures/                # LeNet, AlexNet, VGG, ResNet, residual block
└── image-classifier/             # Project 3: MLP / CNN / ResNet on CIFAR-10 + API + UI
```

---

## 🔗 How the Pieces Connect

```mermaid
flowchart LR
    I["Image HxWxC"] --> C["Convolution + activation"]
    C --> P["Pooling / stride"]
    P --> C2["More conv blocks"]
    C2 --> F["Flatten / global pooling"]
    F --> FC["Fully connected"]
    FC --> S["Softmax -> class probabilities"]
```

---

## 🧰 Requirements

- Python 3.10+
- `numpy`, `matplotlib` (NumPy exercises and plots)
- `torch`, `torchvision` (training, CIFAR-10, ResNet)

```bash
pip install numpy matplotlib torch torchvision
cd 04-cnn/convolution && python practice.py
```
