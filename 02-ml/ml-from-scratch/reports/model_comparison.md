# Model Comparison: From-Scratch (NumPy) vs scikit-learn

Dataset: Wine Quality (red + white, 6497 rows, 11 numeric features + `wine_type`).
Split: 80/20 with `random_state=42`. Numeric features standardized with `StandardScaler` fit on train only.
Binary target for classification: `good wine = quality >= 6` (positive rate: 62.8% train, 65.3% test).

Every model below is implemented in `src/models/` with NumPy. scikit-learn is used only as a reference.

## 1. Regression: predicting `quality`

| Model | Test MSE | Reference (sklearn) MSE | Note |
|---|---|---|---|
| Linear Regression (gradient descent, lr=0.01, 2000 epochs) | 0.5491 | 0.5412 (`LinearRegression`) | Gap comes from the closed-form solution vs. 2000 GD steps |
| Regression Tree (max_depth=5) | 0.5517 | 0.5517 (`DecisionTreeRegressor`) | Predictions identical |

Notes:
- The gap in linear regression is small (+0.008 MSE). Weights differ from sklearn by up to ~0.09. The loss curve flattens after ~1000 epochs, so more epochs or a larger learning rate would close the gap.
- `notebooks/03_regression.ipynb` scales all columns (including dummies), so its scratch MSE is 0.5417. `src/preprocessing.py` scales only numeric columns, as in `02_preprocessing.ipynb`. That is why the number differs here.

## 2. Binary classification: good wine (`quality >= 6`)

Source: `notebooks/04_classification.ipynb`, test set (1300 samples).

| Model | Accuracy (scratch) | Accuracy (sklearn) |
|---|---|---|
| Logistic Regression (gd, lr=0.5, 3000 epochs) | 0.7269 | 0.7254 |
| KNN (k=5) | 0.7469 | 0.7469 |
| Decision Tree (max_depth=10) | 0.7415 | 0.7454 |
| Random Forest (100 trees, max_depth=10) | 0.7923 | 0.7931 |
| Gradient Boosting (100 trees, lr=0.1, depth=3) | 0.7346 | 0.7631 |

Logistic regression precision / recall / F1 (scratch): 0.7859 / 0.7998 / 0.7928.

Notes:
- Logistic regression, KNN, decision tree and random forest match sklearn within ~0.005.
- **Gradient boosting is the largest gap (0.029).** The scratch version fits each tree to the negative gradient and sets leaf values to the mean residual (a first-order step). sklearn uses a Newton step for leaves. This simplification is documented in `gradient_boosting.py`.
- Decision tree accuracy depends strongly on depth. In the depth sweep (`04_classification.ipynb`), test accuracy was 0.709 (depth 2), 0.735 (depth 4), 0.722 (depth 6), 0.743 (depth 8) and 0.742 (depth 10). Training accuracy at depth 10 is 0.887, which shows overfitting. The table above uses depth 10 for comparability with sklearn; depth 8 gave a slightly higher test score.

## 3. Clustering (unsupervised, on scaled features)

Source: `notebooks/05_clustering.ipynb`.

| Algorithm | From scratch | sklearn |
|---|---|---|
| K-Means, k=3: inertia | 36552.87 | 36552.88 |
| K-Means, k=3: silhouette | 0.2428 | 0.2429 |
| DBSCAN (eps=2.0, min_samples=5): clusters | 2 | 2 |
| DBSCAN: noise points | 143 (2.8%) | 143 |

Notes:
- K-Means silhouette is highest at k=4 (0.2544), while k=3 gives 0.2428. The k=3 choice in the notebook is a judgement call: it matches the sharpest drop in inertia after k=2, but k=4 is a reasonable alternative. The notebook values are the reference.
- Noise masks from DBSCAN are identical to sklearn.
- DBSCAN finds one large cluster (5044 points) and one tiny cluster (10 points). This means the density parameters are not well suited to this data. The data is mostly one dense region.

## 4. Dimensionality reduction: PCA

Source: `notebooks/06_pca.ipynb`.

| Component | Explained variance ratio | Cumulative |
|---|---|---|
| PC1 | 0.2906 | 0.2906 |
| PC2 | 0.2209 | 0.5115 |
| PC3 | 0.1377 | 0.6492 |
| PC4 | 0.0851 | 0.7343 |
| PC5 | 0.0638 | 0.7981 |

- The first two components match sklearn exactly (max component difference 1.5e-15).
- About 80% of variance is explained by 5 components, and about 95% by 8.

## 5. Summary

- All ten from-scratch models (linear and logistic regression, KNN, decision tree classifier and regressor, random forest, gradient boosting, K-Means, DBSCAN, PCA) run and match sklearn on the wine data within the tolerances above, except gradient boosting, which is noted below.
- The largest deviation from sklearn is **gradient boosting** (simplified leaf values). Linear regression differs slightly because it uses 2000 gradient steps instead of a closed-form solution.
- Random Forest is the best classifier on this data (accuracy 0.79).

## Limitations

- The classification threshold (`quality >= 6`) is a modelling choice. `quality` is an ordinal score, so other thresholds would change the results.
- Only one train/test split (`random_state=42`) was evaluated. Cross-validation would give more reliable estimates.
- Hyperparameters were chosen by hand, not tuned.
