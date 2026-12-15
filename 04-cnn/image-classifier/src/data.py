"""CIFAR-10 loading and the fixed train / validation / test split shared by every experiment.

Split protocol:
- train: 45,000 images from the official training set (450 per class)
- val:    5,000 images from the official training set (500 per class, stratified, seed 42)
- test:  the official 10,000-image test set, used once per model at the very end
The validation indices are stored in results/splits.json so that every model sees identical data.
"""

from __future__ import annotations

import numpy as np
import torch

from .utils import PROJECT_ROOT, RESULTS_DIR, load_json, save_json

DATA_DIR = PROJECT_ROOT.parent / "data"  # shared with 04-cnn exercises, gitignored
SPLITS_PATH = RESULTS_DIR / "splits.json"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
VAL_PER_CLASS = 500
SPLIT_SEED = 42


def make_stratified_split(labels: np.ndarray, val_per_class: int = VAL_PER_CLASS,
                          seed: int = SPLIT_SEED) -> dict[str, list[int]]:
    """Pick `val_per_class` validation images per class; the rest of the training set is train."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in range(len(CLASSES)):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        val_idx.extend(idx[:val_per_class].tolist())
        train_idx.extend(idx[val_per_class:].tolist())
    return {"train": sorted(train_idx), "val": sorted(val_idx)}


def get_split_indices(labels: np.ndarray) -> dict[str, list[int]]:
    """Load the saved split, or create and save it the first time."""
    if SPLITS_PATH.exists():
        return load_json(SPLITS_PATH)
    split = make_stratified_split(labels)
    save_json({"seed": SPLIT_SEED, "val_per_class": VAL_PER_CLASS,
               "train_size": len(split["train"]), "val_size": len(split["val"]),
               **split}, SPLITS_PATH)
    return split


def _load_raw(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    import torchvision

    ds = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=train, download=True)
    # torchvision stores (N, H, W, C) uint8; models expect (N, C, H, W)
    x = torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(ds.targets, dtype=torch.long)
    return x, y


def load_splits() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Return {"train", "val", "test"} -> (uint8 images (N,3,32,32), long labels (N,))."""
    x_all, y_all = _load_raw(train=True)
    x_test, y_test = _load_raw(train=False)
    idx = get_split_indices(y_all.numpy())
    tr = torch.tensor(idx["train"], dtype=torch.long)
    va = torch.tensor(idx["val"], dtype=torch.long)
    return {
        "train": (x_all[tr], y_all[tr]),
        "val": (x_all[va], y_all[va]),
        "test": (x_test, y_test),
    }
