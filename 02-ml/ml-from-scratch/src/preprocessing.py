"""Data preparation for the wine quality dataset.

Scikit-learn is used only for the train/test split and the StandardScaler
(the same steps as in notebooks/02_preprocessing.ipynb). The models and
metrics in this project are implemented from scratch.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_wine_data

TARGET = "quality"
GOOD_WINE_THRESHOLD = 6


def load_features_and_target():
    """Return one-hot encoded features X and the quality target y."""
    red, white = load_wine_data()
    df = pd.concat([red, white], ignore_index=True)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X = pd.get_dummies(X, columns=["wine_type"], dtype=int)
    return X, y


def make_binary_target(y, threshold=GOOD_WINE_THRESHOLD):
    """Label wines with quality >= threshold as 1 (good), others as 0."""
    return (y >= threshold).astype(int)


def split_and_scale(X, y, test_size=0.2, random_state=42):
    """Split into train/test and standardize numeric features (fit on train only)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    numeric_features = [c for c in X_train.columns if not c.startswith("wine_type_")]

    scaler = StandardScaler()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numeric_features] = scaler.fit_transform(X_train[numeric_features])
    X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])

    return X_train_scaled, X_test_scaled, y_train, y_test
