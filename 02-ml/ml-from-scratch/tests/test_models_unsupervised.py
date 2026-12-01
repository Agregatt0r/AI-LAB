import numpy as np
import pytest
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA

from src.metrics import silhouette_score
from src.models.dbscan import DBSCANScratch
from src.models.kmeans import KMeansScratch
from src.models.pca import PCAScratch
from src.preprocessing import load_features_and_target, split_and_scale


@pytest.fixture(scope="module")
def wine_features():
    X, y = load_features_and_target()
    X_train, _, _, _ = split_and_scale(X, y)
    return X_train.values


def test_kmeans_recovers_separated_blobs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.3, (50, 2)) for c in [(0, 0), (5, 5), (0, 5)]])

    model = KMeansScratch(n_clusters=3, random_state=0).fit(X)

    # Each true blob should map to exactly one cluster
    for start in (0, 50, 100):
        assert len(set(model.labels_[start:start + 50])) == 1
    assert len(set(model.labels_)) == 3


def test_kmeans_matches_sklearn_inertia_on_wine(wine_features):
    scratch = KMeansScratch(n_clusters=3, random_state=42).fit(wine_features)
    sk = KMeans(n_clusters=3, n_init=10, random_state=42).fit(wine_features)

    assert abs(scratch.inertia_ - sk.inertia_) / sk.inertia_ < 0.001


def test_dbscan_matches_sklearn_on_wine(wine_features):
    scratch = DBSCANScratch(eps=2.0, min_samples=5).fit(wine_features)
    sk = DBSCAN(eps=2.0, min_samples=5).fit(wine_features)

    assert scratch.n_clusters_ == len(set(sk.labels_)) - (1 if -1 in sk.labels_ else 0)
    assert np.array_equal(scratch.labels_ == -1, sk.labels_ == -1)


def test_dbscan_flags_outlier():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.2, (100, 2)), [[10.0, 10.0]]])

    labels = DBSCANScratch(eps=0.5, min_samples=5).fit(X).labels_

    assert labels[-1] == -1
    assert (labels[:-1] == 0).all()


def test_pca_matches_sklearn_on_wine(wine_features):
    scratch = PCAScratch().fit(wine_features)
    sk = PCA().fit(wine_features)

    assert np.allclose(scratch.explained_variance_ratio_, sk.explained_variance_ratio_)
    assert np.allclose(np.abs(scratch.components_), np.abs(sk.components_), atol=1e-8)


def test_pca_transform_is_uncorrelated(wine_features):
    Z = PCAScratch(n_components=3).fit_transform(wine_features)
    cov = np.cov(Z, rowvar=False)

    assert np.allclose(cov, np.diag(np.diag(cov)), atol=1e-8)


def test_silhouette_on_kmeans_labels(wine_features):
    labels = KMeansScratch(n_clusters=3, random_state=42).fit(wine_features).labels_
    sk_labels = KMeans(n_clusters=3, n_init=10, random_state=42).fit(wine_features).labels_

    assert abs(silhouette_score(wine_features, labels) - silhouette_score(wine_features, sk_labels)) < 0.01
