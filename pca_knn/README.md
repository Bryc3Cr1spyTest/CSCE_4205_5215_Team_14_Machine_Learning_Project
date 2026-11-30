# PCA + KNN

Owner: Tobi Abolarin

Pipeline on the 561 engineered UCI HAR features:
standardize (optional) → PCA (written from scratch in NumPy) → K-Nearest Neighbors (Euclidean distance).
All learned steps (scaler mean/std, PCA mean and eigenvectors, KNN reference set) are fit only on the training rows of each fold.

## Files
| File | Purpose |
| --- | --- |
| `pca.py` | `PCA` and `Standardizer` classes. PCA centers the data, builds the covariance matrix, eigendecomposes it with `np.linalg.eigh`, sorts by eigenvalue, and keeps components by count or by explained-variance target. Supports whitening and inverse transform. |
| `check_pca.py` | Checks the NumPy PCA against `sklearn.decomposition.PCA` (eigenvalues, variance ratios, components, projections, reconstructions, up to sign), and saves the explained-variance spectrum and a 2D projection for figures. |
| `pca_knn.py` | `PCAKNN` model class, grid search with the shared `Evaluator`, final CV run, and the one-time test run. |

## Running (from the project root, with the venv active)
```bash
python -m pca_knn.check_pca      # PCA correctness check + figure data
python -m pca_knn.pca_knn tune   # grid search, grouped 5-fold CV on the training split
python -m pca_knn.pca_knn cv     # CV results for FINAL_CONFIG
python -m pca_knn.pca_knn test   # retrain on all training rows, score the test split once
```

## Tuning grid
| Setting | Values |
| --- | --- |
| `standardize` | True, False |
| `n_components` | None (all 561, i.e. no reduction), 0.80, 0.90, 0.95, 0.99 (variance targets), 10, 25, 50, 100 |
| `whiten` | False, True |
| `n_neighbors` | 1, 3, 5, 7, 9, 15, 21 |
| `weights` | uniform, distance |

All 504 combinations are scored, and the one with the highest mean CV macro-F1 is used as `FINAL_CONFIG`.

## Final configuration and results
`standardize=False, n_components=0.99 (~153 components), whiten=False, n_neighbors=15, weights='uniform'`

| Split | Macro-F1 | Accuracy |
| --- | --- | --- |
| CV (mean of 5 folds) | 0.895 ± 0.032 | — |
| Test (9 participants) | 0.899 | 0.902 |

Full grid search took about 1.5 hours on the machine in `hardware_info.json`. A single fit + predict on the full split takes under a second.

## Outputs (`results/pca_knn/`)
| File | Contents |
| --- | --- |
| `pca_knn_tuning_cv.csv` | Per-fold results for every grid configuration, including components kept per fold |
| `pca_knn_tuning_summary.csv` | Mean and std CV macro-F1 per configuration, sorted |
| `best_config.json` | Best configuration from tuning |
| `pca_knn_cv*.csv`, `pca_knn_cv_cm.npz` | CV results, per-participant results, and confusion matrices for `FINAL_CONFIG` |
| `pca_knn_test*.csv`, `pca_knn_test_cm.npz` | Test results, per-participant results, and confusion matrix |
| `pca_explained_variance.csv` | Explained variance ratio and cumulative variance per component (raw and standardized) |
| `pca_2d_projection_train.csv` | First two principal components of each training row, with activity and participant |
| `hardware_info.json` | Hardware used for the timed runs |
