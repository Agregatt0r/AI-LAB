"""Training utilities: LR schedule and the stratified split. No dataset download needed."""

import numpy as np
import pytest

from src.data import CLASSES, make_stratified_split
from src.train import lr_at


def test_lr_warmup_is_linear_and_reaches_base_lr():
    base, total, warm = 0.1, 100, 10
    assert lr_at(0, total, warm, base) == pytest.approx(base / 10)
    assert lr_at(warm - 1, total, warm, base) == pytest.approx(base)


def test_lr_cosine_decays_to_zero_at_the_end():
    base, total, warm = 0.1, 100, 10
    assert lr_at(warm, total, warm, base) == pytest.approx(base)
    assert lr_at(total, total, warm, base) == pytest.approx(0.0, abs=1e-12)
    mid = lr_at((total + warm) // 2, total, warm, base)
    assert 0 < mid < base


def test_stratified_split_is_balanced_and_disjoint():
    labels = np.repeat(np.arange(10), 1000)  # 10k images, 1000 per class
    split = make_stratified_split(labels, val_per_class=100, seed=42)
    assert set(split["train"]).isdisjoint(split["val"])
    assert len(split["val"]) == 1000
    assert len(split["train"]) == 9000
    val_labels = labels[split["val"]]
    assert np.bincount(val_labels, minlength=10).tolist() == [100] * 10


def test_split_is_reproducible_and_seed_dependent():
    labels = np.repeat(np.arange(10), 200)
    a = make_stratified_split(labels, val_per_class=20, seed=42)
    b = make_stratified_split(labels, val_per_class=20, seed=42)
    c = make_stratified_split(labels, val_per_class=20, seed=7)
    assert a == b
    assert a["val"] != c["val"]


def test_class_names_match_cifar10_order():
    assert CLASSES[0] == "airplane" and CLASSES[-1] == "truck" and len(CLASSES) == 10
