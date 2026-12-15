# Image Classifier (Project 3): CIFAR-10

An end-to-end image classifier: an MLP baseline, our own CNN, and ResNet-18 adapted to 32×32 images, trained on CIFAR-10 under identical conditions, then deployed as a FastAPI backend with a React frontend.

> **Status:** code, tests and deployment are implemented. Numbers in the Results section are filled in only from runs that were actually executed (see `results/comparison.md`).

---

## 📂 Structure

```
image-classifier/
├── src/
│   ├── data.py              # CIFAR-10 loading, fixed stratified train/val split
│   ├── transforms.py        # normalization, train augmentation (crop+flip), PIL preprocessing
│   ├── models/
│   │   ├── mlp.py           # Model 1: fully connected baseline
│   │   ├── cnn.py           # Model 2: our VGG-style CNN (BN, Dropout, width/depth params)
│   │   └── resnet.py        # Model 3: ResNet-18 for 32x32 (3x3 stem, no max pool)
│   ├── train.py             # shared recipe (SGD+Nesterov, warmup+cosine, best-val checkpoint)
│   ├── evaluate.py          # test metrics, confusion matrix, per-class P/R/F1, latency, throughput
│   ├── compare.py           # comparison table and plots from saved results
│   └── utils.py             # seeds, device selection, JSON helpers
├── experiments/
│   ├── mlp_baseline.py      # MLP run
│   ├── cnn_experiment.py    # CNN run and ablations (no BN / no Dropout / no augmentation)
│   └── resnet_experiment.py # ResNet from scratch, optional ImageNet-pretrained variant
├── backend/app/
│   ├── main.py              # FastAPI: GET /health, POST /predict
│   ├── inference.py         # model loaded once at startup
│   └── config.py            # settings from environment variables
├── frontend/                # React + Vite UI
├── tests/                   # model, transform, training and API tests
├── notebooks/error_analysis.ipynb  # misclassification analysis
├── results/                 # metrics, tables and plots (committed)
├── checkpoints/             # trained weights (NOT committed, see Artifacts)
└── pyproject.toml
```

---

## 🔬 Protocol (why the comparison is fair)

| Item | Setting (identical for every model unless noted) |
|---|---|
| Train split | 45,000 images from the official training set |
| Validation split | 5,000 images from the official training set, 500 per class, stratified, `seed=42`; saved to `results/splits.json` |
| Test split | official 10,000-image test set, evaluated once per final model |
| Normalization | CIFAR-10 training mean/std after scaling to `[0, 1]` (ResNet-pretrained: ImageNet mean/std, labelled separately) |
| Augmentation | random crop (pad 4) + horizontal flip, train split only |
| Optimizer | SGD, Nesterov momentum 0.9, weight decay 5e-4, batch size 128 |
| Schedule | 1 epoch linear warmup, then cosine decay to 0 |
| Model selection | checkpoint with the best **validation** accuracy |
| Seed | 0, one seed per configuration (see Limitations) |

The test set is never read during training or model selection.

### Preprocessing at inference

`uint8 image (1, 3, 32, 32)` → `/255` → per-channel standardization with the same statistics as training. Images that are not 32×32 are resized with bilinear interpolation (the API does this; CIFAR-10 images are already 32×32).

---

## 🧠 Models

| Model | Idea | Notes |
|---|---|---|
| **MLP** | Flatten 3×32×32 → 1024 → 512 → 10 | No spatial prior; this is the baseline |
| **CNN** | 3 stages of `[Conv3×3 → BN → ReLU] × 2 → MaxPool`, widths 32/64/128, then `Dropout → Linear` | Local receptive fields and shared weights |
| **ResNet-18** | torchvision ResNet-18 with a 3×3 stride-1 stem and no max pool | Residual blocks, see `04-cnn/architectures` |

Parameter counts are reported by `evaluate.py` and appear in the results table.

---

## 🚀 Running it locally

### 1. Environment

```bash
cd 04-cnn/image-classifier
python -m pip install -e ".[api,dev]"
cd frontend && npm install && cd ..
```

### 2. Tests (no dataset or checkpoint needed)

```bash
python -m pytest -q tests/
cd frontend && npm test && cd ..
```

### 3. Train and evaluate

The first run downloads CIFAR-10 (~170 MB) into `04-cnn/data/`.

```bash
# The reported results used --epochs 15 (default is 30). ResNet-18 takes ~55 min on an M4 (MPS).
python experiments/mlp_baseline.py --epochs 15
python experiments/cnn_experiment.py --ablation --epochs 15
python experiments/resnet_experiment.py --epochs 15    # add --pretrained for the transfer run
python -m src.evaluate --name mlp_baseline
python -m src.evaluate --name cnn_main
python -m src.evaluate --name resnet_scratch
python -m src.compare                                  # tables and plots in results/
```

### 4. Run the API and the UI

```bash
# backend: http://127.0.0.1:8000 (interactive docs at /docs)
MODEL_CHECKPOINT=checkpoints/cnn_main.pt python -m uvicorn app.main:app --app-dir backend --port 8000

# frontend: http://localhost:5173
cd frontend && npm run dev
```

### API

- `GET /health` → `{"status", "model_kind", "device", "best_epoch", "val_accuracy"}`
- `POST /predict` (multipart field `file`) → `{"predicted_class", "confidence", "top_k", "probabilities", "filename"}`
- Errors: `415` unsupported content type, `413` file larger than 5 MB, `400` empty or corrupt image, `422` missing field, `503` model not loaded.

```bash
curl -F "file=@cat.png;type=image/png" http://127.0.0.1:8000/predict
```

---

## 📦 Artifacts

- Checkpoints (`checkpoints/*.pt`) and the CIFAR-10 cache (`04-cnn/data/`) are ignored by Git. Keep weights in separate storage (for example GitHub Releases) and point `MODEL_CHECKPOINT` at them.
- `results/` (JSON, Markdown, PNG) is committed; it is the source of every number reported here.

---

## 📊 Results

Generated by `python -m src.compare` into `results/comparison.md`. All runs: **15 epochs** (not the 30-epoch default), seed 0, Apple M4 with PyTorch MPS, identical splits and recipe. Test metrics come from the checkpoint with the best validation accuracy.

| Model | Params | Test acc | Test macro-F1 | Val acc | Best epoch | Train time (s) | Latency bs=1 (ms) | Throughput bs=128 (img/s) | Checkpoint (MB) |
|---|---|---|---|---|---|---|---|---|---|
| mlp_baseline | 3,676,682 | 48.76% | 0.4809 | 48.72% | 15 | 51 | 0.79 | 89646 | 14.71 |
| cnn_main | 307,946 | 87.13% | 0.8712 | 88.02% | 14 | 311 | 2.23 | 12303 | 1.25 |
| cnn_no_augment | 307,946 | 86.16% | 0.8615 | 86.68% | 14 | 292 | 1.50 | 5981 | 1.25 |
| cnn_no_bn | 307,498 | 84.71% | 0.8468 | 85.76% | 15 | 295 | 0.96 | 5943 | 1.24 |
| cnn_no_dropout | 307,946 | 88.14% | 0.8811 | 88.60% | 14 | 270 | 1.73 | 7231 | 1.25 |
| resnet_scratch | 11,173,962 | 91.29% | 0.9124 | 92.50% | 14 | 3350 | 5.08 | 821 | 44.77 |

Latency bs=1 is the median time of one forward call on one image (200 repeats, preprocessing included). Single-image latency on MPS is dominated by launch overhead and is noisy: `cnn_main`, `cnn_no_dropout` and `cnn_no_augment` have identical architectures but differ in bs=1 latency (2.23 / 1.73 / 1.50 ms), and so do their throughputs (12303 / 7231 / 5981 img/s). Only large gaps (MLP vs ResNet) should be trusted. Per-image time at batch 128: MLP 0.011 ms, CNN 0.081 ms, ResNet-18 1.218 ms (from `results/comparison.json`).

### Overfitting signals (last epoch)

| Run | Final train loss | Final val loss | Train acc - val acc |
|---|---|---|---|
| mlp_baseline | 1.385 | 1.493 | 0.014 |
| cnn_main | 0.297 | 0.353 | 0.019 |
| cnn_no_augment | 0.033 | 0.473 | 0.127 |
| cnn_no_bn | 0.395 | 0.421 | 0.005 |
| cnn_no_dropout | 0.242 | 0.339 | 0.033 |
| resnet_scratch | 0.102 | 0.241 | 0.043 |

Train accuracy is measured on augmented images in training mode, so the gap understates overfitting for augmented runs.

### What the numbers show

- **MLP vs CNN:** the CNN is about 38 points more accurate with about 12x fewer parameters (0.31M vs 3.68M). The MLP also underfits (train loss 1.385): flattening discards spatial structure.
- **ResNet-18 vs CNN:** +4.2 points test accuracy, but 36x more parameters, about 11x longer training (3350 s vs 311 s) and about 15x slower per image at batch 128.
- **Augmentation:** without it the CNN reaches train loss 0.033 while val loss is 0.473 (train/val accuracy gap 12.7 points): clear overfitting. With crop+flip the gap is 1.9 points and test accuracy is 1.0 point higher.
- **BatchNorm:** removing it cost 2.4 points of test accuracy at the same LR and epochs.
- **Dropout (0.3):** did **not** help here; the variant without dropout scored 1.0 point higher. With one seed and 15 epochs this may be partly noise. We do not claim dropout is harmful in general.
- **Confusions:** every model confuses cat and dog most (CNN: dog->cat 106, cat->dog 94; ResNet: cat->dog 103, dog->cat 67). Weakest classes by F1 for CNN and ResNet are cat, dog and bird. The MLP also mixes automobile and truck (259 automobile->truck).
- **Confidence (ResNet):** mean max-softmax is 0.962 on correct and 0.714 on wrong predictions (`notebooks/error_analysis.ipynb`).

Plots: `results/learning_curves.png`, `results/per_class_f1.png`, `results/confusion_<run>.png`.

### Not done

- The ImageNet-pretrained ResNet run (`--pretrained`) was **not executed**, so there are no transfer-learning numbers. Only the from-scratch ResNet is reported.
- 15 epochs instead of 30 because of compute time; longer training would change the absolute numbers.

### Deployed model

`checkpoints/best.pt` was a copy of `checkpoints/resnet_scratch.pt` (best test accuracy, 91.29%); verified end to end with `/health` and `/predict`. It is not in Git: recreate it by training, then `cp checkpoints/resnet_scratch.pt checkpoints/best.pt`.

---

## ⚠️ Limitations

- One seed per configuration. Differences of a few tenths of a percent are within run-to-run noise and should not be over-interpreted.
- Latency is measured on one machine (Apple M4, PyTorch MPS when available) with one protocol for all models: `inference_mode`, device synchronization, preprocessing included.
- The ImageNet-pretrained ResNet uses ImageNet normalization and a new stem; it is reported separately and is not a from-scratch result.

