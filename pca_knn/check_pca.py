# Verifies the NumPy PCA against scikit-learn's PCA on the training features,
# and saves the explained variance spectrum and a 2-component projection
# (both fit on the training split only) for report figures.
#
# Run from the project root:
#   python -m pca_knn.check_pca

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as SklearnPCA

from data_preparation.data_preparation import load_split, load_activity_labels
from evaluation.evaluator import PROJECT_ROOT
from pca_knn.pca import PCA, Standardizer

RESULTS_DIR = PROJECT_ROOT / 'results' / 'pca_knn'


def compare(X, n_components, whiten=False):
    ours = PCA(n_components=n_components, whiten=whiten).fit(X)
    ref = SklearnPCA(n_components=n_components, whiten=whiten, svd_solver='full').fit(X)
    Z_ours, Z_ref = ours.transform(X), ref.transform(X)

    # Eigenvectors are only defined up to sign, so align signs column by column.
    signs = np.sign(np.sum(Z_ours * Z_ref, axis=0))
    Z_ref = Z_ref * signs

    checks = {
        'n_components': ours.n_components_ == ref.n_components_,
        'explained_variance': np.allclose(ours.explained_variance_, ref.explained_variance_, rtol=1e-6, atol=1e-10),
        'explained_variance_ratio': np.allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_, rtol=1e-6, atol=1e-10),
        'components': np.allclose(ours.components_, ref.components_ * signs[:, None], atol=1e-6),
        'projection': np.allclose(Z_ours, Z_ref, atol=1e-6),
        'reconstruction': np.allclose(ours.inverse_transform(Z_ours), ref.inverse_transform(ref.transform(X)), atol=1e-6),
    }
    status = 'PASS' if all(checks.values()) else 'FAIL'
    failed = [name for name, ok in checks.items() if not ok]
    print(f'[{status}] n_components={n_components!s:>5} whiten={whiten!s:>5} '
          f'kept={ours.n_components_:>3}' + (f'  failed: {failed}' if failed else ''))
    return all(checks.values())


def main():
    data = load_split(splits=('train',), features=('eng',))
    X, y = data['X_train_eng'], data['y_train']
    X_std = Standardizer().fit(X).transform(X)

    print('Comparing NumPy PCA to sklearn PCA on the training features:')
    ok = True
    for X_in, label in [(X, 'raw features'), (X_std, 'standardized')]:
        print(f'  {label}:')
        for n in [2, 10, 50, 0.90, 0.95, 0.99]:
            for whiten in [False, True]:
                ok &= compare(X_in, n, whiten)
    print('All checks passed.' if ok else 'Some checks FAILED.')

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Explained variance spectrum (fit on all training rows)
    rows = []
    for X_in, label in [(X, False), (X_std, True)]:
        ratios = PCA().fit(X_in).all_explained_variance_ratio_
        cumulative = np.cumsum(ratios)
        for i, (r, c) in enumerate(zip(ratios, cumulative), 1):
            rows.append({'standardized': label, 'component': i,
                         'explained_variance_ratio': r, 'cumulative': c})
        for target in [0.80, 0.90, 0.95, 0.99]:
            k = int(np.searchsorted(cumulative, target) + 1)
            print(f'standardized={label!s:>5}: {k:>3} components reach {target:.0%} variance')
    pd.DataFrame(rows).to_csv(RESULTS_DIR / 'pca_explained_variance.csv', index=False)

    # First two components per training row, coloured by activity in plots
    labels = load_activity_labels()
    Z = PCA(n_components=2).fit(X_std).transform(X_std)
    pd.DataFrame({'pc1': Z[:, 0], 'pc2': Z[:, 1], 'label': y,
                  'activity': [labels[i] for i in y],
                  'participant': data['subject_train']}).to_csv(
        RESULTS_DIR / 'pca_2d_projection_train.csv', index=False)
    print(f'Saved spectrum and 2D projection to {RESULTS_DIR}')


if __name__ == '__main__':
    main()
