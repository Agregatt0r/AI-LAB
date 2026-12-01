import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from src.metrics import mean_squared_error
from src.models.decision_tree import DecisionTreeRegressorScratch
from src.models.linear_regression import LinearRegressionScratch
from src.preprocessing import load_features_and_target, split_and_scale


@pytest.fixture(scope="module")
def wine_split():
    X, y = load_features_and_target()
    return split_and_scale(X, y)


def test_linear_regression_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    true_w = np.array([2.0, -1.0, 0.5])
    y = X @ true_w + 3.0

    model = LinearRegressionScratch(learning_rate=0.1, epochs=3000).fit(X, y)

    assert np.allclose(model.weights, true_w, atol=1e-3)
    assert np.isclose(model.bias, 3.0, atol=1e-3)


def test_linear_regression_loss_decreases():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    y = X @ np.array([1.0, 2.0]) + rng.normal(scale=0.1, size=200)

    model = LinearRegressionScratch(learning_rate=0.05, epochs=1000).fit(X, y)

    history = np.array(model.loss_history)
    assert history[0] > history[-1]
    # Once converged, tiny float noise is allowed; no real increase should happen
    assert np.all(np.diff(history) <= 1e-6)


def test_linear_regression_matches_sklearn_on_wine(wine_split):
    X_train, X_test, y_train, y_test = wine_split

    scratch = LinearRegressionScratch(learning_rate=0.01, epochs=2000).fit(X_train, y_train)
    sk = LinearRegression().fit(X_train, y_train)

    mse_scratch = mean_squared_error(y_test, scratch.predict(X_test))
    mse_sk = mean_squared_error(y_test, sk.predict(X_test))
    assert abs(mse_scratch - mse_sk) < 0.01


def test_regression_tree_matches_sklearn_on_wine(wine_split):
    X_train, X_test, y_train, y_test = wine_split

    scratch = DecisionTreeRegressorScratch(max_depth=5).fit(X_train, y_train)
    sk = DecisionTreeRegressor(max_depth=5, random_state=42).fit(X_train, y_train)

    assert np.allclose(scratch.predict(X_test), sk.predict(X_test))
