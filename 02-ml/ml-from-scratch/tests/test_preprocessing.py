import numpy as np
import pandas as pd

from src.preprocessing import (
    GOOD_WINE_THRESHOLD,
    load_features_and_target,
    make_binary_target,
    split_and_scale,
)


def test_load_features_and_target_shapes():
    X, y = load_features_and_target()

    assert X.shape[0] == 6497
    assert "quality" not in X.columns
    assert "wine_type_red" in X.columns and "wine_type_white" in X.columns
    assert y.name == "quality"


def test_split_and_scale_uses_train_statistics_only():
    X, y = load_features_and_target()
    X_train, X_test, y_train, y_test = split_and_scale(X, y)

    assert len(X_train) == 5197 and len(X_test) == 1300
    numeric = [c for c in X_train.columns if not c.startswith("wine_type_")]

    # Scaled training features have mean 0 and std 1
    assert np.allclose(X_train[numeric].mean().values, 0, atol=1e-8)
    assert np.allclose(X_train[numeric].std(ddof=0).values, 1, atol=1e-8)

    # Dummy columns are left untouched
    assert set(X_train["wine_type_red"].unique()) <= {0, 1}


def test_make_binary_target():
    y = pd.Series([3, 5, 6, 7, 9])
    yb = make_binary_target(y)

    assert GOOD_WINE_THRESHOLD == 6
    assert yb.tolist() == [0, 0, 1, 1, 1]
