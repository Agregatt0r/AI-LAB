# ml-from-scratch

Machine learning algorithms implemented from scratch with NumPy, applied to the Wine Quality dataset (red + white wines). Each algorithm is compared against its scikit-learn counterpart.

## Structure

```
ml-from-scratch/
├── README.md
├── requirements.txt
├── pytest.ini
├── data/
│   ├── raw/                  # winequality-red.csv, winequality-white.csv
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_regression.ipynb       # Linear regression (gradient descent) vs sklearn
│   ├── 04_classification.ipynb   # Logistic regression, KNN, trees, RF, GB
│   ├── 05_clustering.ipynb       # K-Means, DBSCAN
│   └── 06_pca.ipynb
├── src/
│   ├── data_loader.py        # download/cache raw CSVs
│   ├── preprocessing.py      # features/target, binary label, split + scaling
│   ├── metrics.py            # MAE, MSE, RMSE, R2, accuracy, precision/recall/F1, silhouette
│   └── models/
│       ├── linear_regression.py
│       ├── logistic_regression.py
│       ├── knn.py
│       ├── decision_tree.py      # classifier and regressor
│       ├── random_forest.py
│       ├── gradient_boosting.py
│       ├── kmeans.py
│       ├── dbscan.py
│       └── pca.py
├── tests/                    # pytest: from-scratch vs sklearn on wine data
└── reports/
    └── model_comparison.md   # results and limitations
```

## Setup

Tested with Python 3.14 and the versions pinned in `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Running

Run the tests from the project root:

```bash
python -m pytest -q
```

Notebooks in `notebooks/` add the project root to `sys.path` automatically, so they can be run from that folder. Run `03_regression.ipynb` from the project root or add the same path setup to its first cell (see the Known issues section).

## Data

The data is downloaded from the UCI repository on first use and cached in `data/raw/`. `wine_type` (red/white) is one-hot encoded. The target is `quality`. For classification the target is binarized as `quality >= 6` (good wine).

## Results

See [reports/model_comparison.md](reports/model_comparison.md) for all numbers. In short, the from-scratch implementations match scikit-learn closely for linear/logistic regression, KNN, decision trees, random forest, K-Means, DBSCAN and PCA. The main gap is gradient boosting, which uses a simplified first-order leaf update.

## Known issues

- `notebooks/03_regression.ipynb`, cell 0 (the original code) imports `src`, which fails when the kernel starts in `notebooks/`. Cell 1 of the same notebook loads the data directly from the URL and works.
- Linear regression in `03_regression.ipynb` scales dummy columns too; `src/preprocessing.py` does not. The resulting test MSE differs slightly (0.5417 vs 0.5491).

## Scope and limitations

- Models are educational implementations. They lack many features of production libraries (regularization in linear models, Newton leaf updates in boosting, parallelism).
- A single train/test split with a fixed seed is used. No cross-validation or hyperparameter search.

