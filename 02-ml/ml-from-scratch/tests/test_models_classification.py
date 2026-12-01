import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.metrics import accuracy_score
from src.models.decision_tree import DecisionTreeClassifierScratch
from src.models.knn import KNNClassifierScratch
from src.models.logistic_regression import LogisticRegressionScratch, sigmoid
from src.models.random_forest import RandomForestClassifierScratch
from src.models.gradient_boosting import GradientBoostingClassifierScratch
from src.preprocessing import load_features_and_target, make_binary_target, split_and_scale


@pytest.fixture(scope="module")
def wine_binary_split():
    X, y = load_features_and_target()
    X_train, X_test, y_train, y_test = split_and_scale(X, y)
    return X_train, X_test, make_binary_target(y_train).values, make_binary_target(y_test).values


def test_sigmoid_properties():
    assert np.isclose(sigmoid(0.0), 0.5)
    assert np.all(sigmoid(np.array([-1000.0, 1000.0])) >= 0)
    assert np.all(sigmoid(np.array([-1000.0, 1000.0])) <= 1)


def test_logistic_regression_separates_linear_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    model = LogisticRegressionScratch(learning_rate=0.5, epochs=2000).fit(X, y)

    assert accuracy_score(y, model.predict(X)) > 0.95
    assert model.loss_history[0] > model.loss_history[-1]


def test_logistic_regression_close_to_sklearn_on_wine(wine_binary_split):
    X_train, X_test, y_train, y_test = wine_binary_split

    scratch = LogisticRegressionScratch(learning_rate=0.5, epochs=3000).fit(X_train, y_train)
    sk = LogisticRegression(max_iter=5000).fit(X_train, y_train)

    assert abs(accuracy_score(y_test, scratch.predict(X_test)) - accuracy_score(y_test, sk.predict(X_test))) < 0.02


def test_knn_matches_sklearn_on_wine(wine_binary_split):
    X_train, X_test, y_train, y_test = wine_binary_split

    scratch = KNNClassifierScratch(n_neighbors=5).fit(X_train, y_train)
    sk = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)

    assert np.array_equal(scratch.predict(X_test), sk.predict(X_test))


def test_decision_tree_matches_sklearn_on_wine(wine_binary_split):
    X_train, X_test, y_train, y_test = wine_binary_split

    scratch = DecisionTreeClassifierScratch(max_depth=5).fit(X_train, y_train)
    sk = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X_train, y_train)

    assert abs(accuracy_score(y_test, scratch.predict(X_test)) - accuracy_score(y_test, sk.predict(X_test))) < 0.01


def test_decision_tree_learns_simple_rule():
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = DecisionTreeClassifierScratch(max_depth=1).fit(X, y)

    assert np.array_equal(model.predict(X), y)


def test_random_forest_reasonable_on_wine(wine_binary_split):
    X_train, X_test, y_train, y_test = wine_binary_split

    scratch = RandomForestClassifierScratch(n_estimators=30, random_state=42).fit(X_train, y_train)
    sk = RandomForestClassifier(n_estimators=30, random_state=42).fit(X_train, y_train)

    acc_scratch = accuracy_score(y_test, scratch.predict(X_test))
    acc_sk = accuracy_score(y_test, sk.predict(X_test))
    assert acc_scratch > 0.78
    assert abs(acc_scratch - acc_sk) < 0.03


def test_gradient_boosting_learns_on_wine(wine_binary_split):
    X_train, X_test, y_train, y_test = wine_binary_split

    model = GradientBoostingClassifierScratch(n_estimators=50, learning_rate=0.1, max_depth=3).fit(X_train, y_train)

    assert accuracy_score(y_test, model.predict(X_test)) > 0.70
