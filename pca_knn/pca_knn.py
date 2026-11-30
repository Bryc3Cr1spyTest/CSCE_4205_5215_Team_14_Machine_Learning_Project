# PCA + KNN pipeline on the 561 engineered UCI HAR features.
#
# Run from the project root:
#   python -m pca_knn.pca_knn tune   # grid search with grouped 5-fold CV (train split only)
#   python -m pca_knn.pca_knn cv     # CV results for FINAL_CONFIG (for comparison tables)
#   python -m pca_knn.pca_knn test   # train on all training rows with FINAL_CONFIG, score test once
#
# The test step should only be run after FINAL_CONFIG is chosen from the tuning results.

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from evaluation.evaluator import (
    Evaluator,
    fit_predict_timing,
    save_results,
    save_participant_results,
    save_confusion_matrices,
    save_hardware_info,
    PROJECT_ROOT,
)
from pca_knn.pca import PCA, Standardizer

SEED = 14
RESULTS_DIR = 'results/pca_knn'

# Every combination below is scored with grouped 5-fold CV.
# n_components: None keeps all 561 components (no reduction, so this is the
# plain KNN baseline), floats are explained-variance targets, ints are fixed sizes.
GRID = {
    'standardize': [True, False],
    'n_components': [None, 0.80, 0.90, 0.95, 0.99, 10, 25, 50, 100],
    'whiten': [False, True],
    'n_neighbors': [1, 3, 5, 7, 9, 15, 21],
    'weights': ['uniform', 'distance'],
}

# Chosen from results/pca_knn/pca_knn_tuning_summary.csv (highest mean CV macro-F1,
# 0.8951 +/- 0.0319 across folds). 0.99 variance keeps ~153 of 561 components.
FINAL_CONFIG = {'standardize': False, 'n_components': 0.99, 'whiten': False,
                'n_neighbors': 15, 'weights': 'uniform'}


# Standardize (optional) -> PCA -> KNN with Euclidean distance.
# Every learned step is fit only on the rows passed to fit().
class PCAKNN:
    def __init__(self, standardize=True, n_components=0.95, whiten=False,
                 n_neighbors=5, weights='uniform'):
        self.standardize = standardize
        self.n_components = n_components
        self.whiten = whiten
        self.n_neighbors = n_neighbors
        self.weights = weights

    def _prep(self, X):
        if self.standardize:
            X = self.scaler_.transform(X)
        return self.pca_.transform(X)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        if self.standardize:
            self.scaler_ = Standardizer().fit(X)
            X = self.scaler_.transform(X)
        self.pca_ = PCA(n_components=self.n_components, whiten=self.whiten).fit(X)
        self.knn_ = KNeighborsClassifier(n_neighbors=self.n_neighbors, weights=self.weights,
                                         metric='euclidean', n_jobs=-1)
        self.knn_.fit(self.pca_.transform(X), y)
        return self

    def predict(self, X):
        return self.knn_.predict(self._prep(X))


def make_model_fn(config):
    def model_fn(X_train, y_train, X_eval):
        return fit_predict_timing(lambda: PCAKNN(**config), X_train, y_train, X_eval)
    return model_fn


def _config_columns(config, n_kept):
    cols = {key: str(value) for key, value in config.items()}
    cols['n_components_kept'] = n_kept
    return cols


def tune():
    evaluator = Evaluator('eng')
    out_path = PROJECT_ROOT / RESULTS_DIR / 'pca_knn_tuning_cv.csv'
    if out_path.exists():
        out_path.unlink()  # save_results appends, so start fresh on a re-run

    keys = list(GRID)
    configs = [dict(zip(keys, values)) for values in itertools.product(*GRID.values())]
    summary = []
    for i, config in enumerate(configs, 1):
        result = evaluator.evaluate_cv(make_model_fn(config), 'pca_knn_tuning')

        # Components kept per fold (variance targets can pick different k per fold)
        kept = []
        for train_idx, _ in evaluator.cv_splits:
            X = evaluator.X_train[train_idx]
            if config['standardize']:
                X = Standardizer().fit(X).transform(X)
            kept.append(PCA(config['n_components']).fit(X).n_components_)
        for row, k in zip(result['rows'], kept):
            row.update(_config_columns(config, k))
        save_results(result, RESULTS_DIR, 'pca_knn_tuning_cv.csv', seed=SEED)

        f1s = np.array([row['macro_f1'] for row in result['rows']])
        summary.append({**config, 'mean_macro_f1': f1s.mean(), 'std_macro_f1': f1s.std(ddof=1),
                        'mean_components': float(np.mean(kept))})
        print(f'[{i}/{len(configs)}] {config} -> mean macro-F1 {f1s.mean() * 100:.2f}%')

    df = pd.DataFrame(summary).sort_values('mean_macro_f1', ascending=False)
    df.to_csv(PROJECT_ROOT / RESULTS_DIR / 'pca_knn_tuning_summary.csv', index=False)
    print('\nTop 10 configurations:')
    print(df.head(10).to_string(index=False))

    best = df.iloc[0].to_dict()
    best_config = {key: _native(best[key]) for key in keys}
    with open(PROJECT_ROOT / RESULTS_DIR / 'best_config.json', 'w') as f:
        json.dump(best_config, f, indent=2)
    print(f'\nBest configuration: {best_config}')


def _native(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and value.is_integer() and value >= 1:
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _require_final_config():
    if FINAL_CONFIG is None:
        raise SystemExit('Set FINAL_CONFIG in pca_knn/pca_knn.py from the tuning results first.')
    return FINAL_CONFIG


def final_cv():
    config = _require_final_config()
    evaluator = Evaluator('eng')
    result = evaluator.evaluate_cv(make_model_fn(config), 'pca_knn')
    for row in result['rows']:
        row.update({key: str(value) for key, value in config.items()})
    save_results(result, RESULTS_DIR, 'pca_knn_cv.csv', seed=SEED)
    save_participant_results(result, RESULTS_DIR, 'pca_knn_cv_participants.csv')
    save_confusion_matrices(result, RESULTS_DIR, 'pca_knn_cv_cm.npz')
    f1s = [row['macro_f1'] for row in result['rows']]
    print(f'CV macro-F1 per fold: {np.round(f1s, 4)}  mean {np.mean(f1s):.4f}')


def test():
    config = _require_final_config()
    evaluator = Evaluator('eng')
    save_hardware_info(RESULTS_DIR, 'hardware_info.json')
    result = evaluator.evaluate_test(make_model_fn(config), 'pca_knn')
    for row in result['rows']:
        row.update({key: str(value) for key, value in config.items()})
    save_results(result, RESULTS_DIR, 'pca_knn_test.csv', seed=SEED)
    save_participant_results(result, RESULTS_DIR, 'pca_knn_test_participants.csv')
    save_confusion_matrices(result, RESULTS_DIR, 'pca_knn_test_cm.npz')
    row = result['rows'][0]
    print(f"Test macro-F1 {row['macro_f1']:.4f}  accuracy {row['accuracy']:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PCA + KNN tuning and evaluation.')
    parser.add_argument('step', choices=['tune', 'cv', 'test'])
    step = parser.parse_args().step
    {'tune': tune, 'cv': final_cv, 'test': test}[step]()
