import numpy as np


# Principal Component Analysis implemented with NumPy matrix operations.
# Steps in fit: center the data with the training mean, compute the sample
# covariance matrix, eigendecompose it, and keep the top eigenvectors
# (sorted by eigenvalue) as the principal axes.
#
# n_components:
#   None            -> keep every component (pure rotation, no reduction)
#   int >= 1        -> keep exactly that many components
#   float in (0, 1) -> keep the fewest components whose cumulative
#                      explained variance ratio reaches that value
# whiten: divide each projected component by its standard deviation so
#         every kept component has unit variance.
class PCA:
    def __init__(self, n_components=None, whiten=False):
        self.n_components = n_components
        self.whiten = whiten

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f'PCA expects a 2D array, given shape: {X.shape}.')
        n_samples, n_features = X.shape
        if n_samples < 2:
            raise ValueError('PCA needs at least 2 samples.')

        # Centering
        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_

        # Sample covariance matrix (n_features x n_features)
        cov = (X_centered.T @ X_centered) / (n_samples - 1)

        # Eigendecomposition. eigh is used since cov is symmetric;
        # it returns eigenvalues in ascending order, so reverse them.
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        # Tiny negative eigenvalues can appear from floating point error
        eigvals = np.clip(eigvals, 0.0, None)

        # Deterministic sign: make the largest-magnitude entry of each
        # eigenvector positive (eigenvectors are only defined up to sign).
        max_idx = np.argmax(np.abs(eigvecs), axis=0)
        signs = np.sign(eigvecs[max_idx, np.arange(n_features)])
        signs[signs == 0] = 1.0
        eigvecs = eigvecs * signs

        total_var = eigvals.sum()
        ratios = eigvals / total_var if total_var > 0 else np.zeros_like(eigvals)

        k = self._choose_k(ratios, n_features)

        self.n_components_ = k
        self.components_ = eigvecs[:, :k].T          # (k, n_features)
        self.explained_variance_ = eigvals[:k]
        self.explained_variance_ratio_ = ratios[:k]
        self.all_explained_variance_ratio_ = ratios  # full spectrum, for plots
        return self

    def _choose_k(self, ratios, n_features):
        n = self.n_components
        if n is None:
            return n_features
        if isinstance(n, (float, np.floating)) and 0 < n < 1:
            cumulative = np.cumsum(ratios)
            k = int(np.searchsorted(cumulative, n) + 1)
            return min(k, n_features)
        if isinstance(n, (int, np.integer)) and 1 <= n <= n_features:
            return int(n)
        raise ValueError(f'n_components given: {n}. Allowed: None, int in [1, {n_features}], or float in (0, 1).')

    def transform(self, X):
        if not hasattr(self, 'components_'):
            raise RuntimeError('PCA must be fit before transform.')
        X = np.asarray(X, dtype=np.float64)
        Z = (X - self.mean_) @ self.components_.T
        if self.whiten:
            std = np.sqrt(self.explained_variance_)
            std[std == 0] = 1.0
            Z = Z / std
        return Z

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        Z = np.asarray(Z, dtype=np.float64)
        if self.whiten:
            Z = Z * np.sqrt(self.explained_variance_)
        return Z @ self.components_ + self.mean_


# Standardizes features to zero mean and unit variance using statistics
# from the training data only. Constant features are left unscaled.
class Standardizer:
    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
        self.std_ = std
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
