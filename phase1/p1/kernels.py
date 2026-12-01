"""Kernel ridge regression and multinomial kernel logistic regression on standardized inputs.

One Gram matrix and one eigendecomposition per (training partition, kernel, bandwidth) serve every regularization value."""
import warnings
from collections import defaultdict

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

EIG_KEEP = 1e-10      # retained eigenvalues: d > EIG_KEEP * max(d)
NEG_EIG_FLAG = 1e-8   # report min(d) < -NEG_EIG_FLAG * max(d)


class KernelNote(UserWarning):
    pass


def distances(A, B, kernel):
    return {"linear": lambda: A @ B.T, "rbf": lambda: cdist(A, B, "sqeuclidean"), "laplacian": lambda: cdist(A, B, "cityblock")}[kernel]()


def bandwidth(kernel, mult, X, D):
    """RBF: the E1 SVM scale mult / (p * Var(X)); Laplacian: mult / median positive pairwise training L1 distance."""
    if kernel == "rbf":
        return mult / (X.shape[1] * X.var())
    if kernel == "laplacian":
        d = D[np.triu_indices_from(D, 1)]
        d = d[d > 0]
        if not len(d):
            raise ValueError("Laplacian bandwidth undefined: no positive pairwise L1 distance")
        return mult / np.median(d)
    return None


def gram(D, kernel, gamma, p):
    return D / p if kernel == "linear" else np.exp(-gamma * D)


def spectrum(K):
    d, U = eigh((K + K.T) / 2)
    if d.min() < -NEG_EIG_FLAG * d.max():
        warnings.warn(f"negative eigenvalue: min/max = {d.min() / d.max():.2e}", KernelNote)
    return U, d


def ridge(U, d, y, k, lam):
    """Dual coefficients A solving (K + lam I) A = onehot(y) through the eigendecomposition of K."""
    return U @ ((U.T @ np.eye(k)[y]) / (d + lam)[:, None])


def logistic(U, d, y, lam, max_iter):
    """Exact training feature map Z = U sqrt(d) and L2 multinomial logistic regression with C = 1/(n lam);
    returns (model, projection taking a test Gram block to Z_test)."""
    keep = d > EIG_KEEP * d.max()
    Z, proj = U[:, keep] * np.sqrt(d[keep]), U[:, keep] / np.sqrt(d[keep])
    for it in (max_iter, 2 * max_iter):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            lr = LogisticRegression(l1_ratio=0.0, solver="lbfgs", C=1 / (len(y) * lam), max_iter=it).fit(Z, y)
        if not any(issubclass(x.category, ConvergenceWarning) for x in w):
            return lr, proj
        warnings.warn(f"retry: klr max_iter={2 * max_iter}" if it == max_iter else f"klr not converged at max_iter={it}", KernelNote)
    return lr, proj


class _Kernel(ClassifierMixin, BaseEstimator):
    def __init__(self, kernel="rbf", gamma_mult=1.0, lam=1.0, max_iter=1000):
        self.kernel = kernel
        self.gamma_mult = gamma_mult
        self.lam = lam
        self.max_iter = max_iter

    def fit(self, X, y):
        self.classes_, y = np.unique(y, return_inverse=True)
        self.X_ = X
        D = distances(X, X, self.kernel)
        self.gamma_ = bandwidth(self.kernel, self.gamma_mult, X, D)
        self._head(*spectrum(gram(D, self.kernel, self.gamma_, X.shape[1])), y)
        return self

    def _k(self, X):
        return gram(distances(X, self.X_, self.kernel), self.kernel, self.gamma_, self.X_.shape[1])

    def predict(self, X):
        return self.classes_[np.argmax(self._scores(X), axis=1)]


class KernelRidgeClassifier(_Kernel):
    """Uncentered kernel, no intercept, one-hot squared loss; decision_function returns raw class scores."""

    def _head(self, U, d, y):
        self.dual_ = ridge(U, d, y, len(self.classes_), self.lam)

    def decision_function(self, X):
        return self._k(X) @ self.dual_

    _scores = decision_function


class KernelLogisticClassifier(_Kernel):
    """Mean cross-entropy + lam/2 ||W||_F^2 in the exact training-kernel feature space, unpenalized intercept."""

    def _head(self, U, d, y):
        self.lr_, self.proj_ = logistic(U, d, y, self.lam, self.max_iter)

    def predict_proba(self, X):
        return self.lr_.predict_proba(self._k(X) @ self.proj_)

    _scores = predict_proba


def candidate_predictions(Xtr, ytr, Xte, cands: list[dict], loss: str, max_iter=1000) -> list[np.ndarray]:
    """Predicted labels on Xte for every candidate, reusing distances per kernel and spectra per bandwidth."""
    classes, yi = np.unique(ytr, return_inverse=True)
    groups = defaultdict(list)
    for i, c in enumerate(cands):
        groups[c["kernel"], c.get("gamma_mult")].append(i)
    dist = {}
    out = [None] * len(cands)
    for (kern, mult), idx in groups.items():
        if kern not in dist:
            dist[kern] = distances(Xtr, Xtr, kern), distances(Xte, Xtr, kern)
        Dtr, Dte = dist[kern]
        g = bandwidth(kern, mult, Xtr, Dtr)
        U, d = spectrum(gram(Dtr, kern, g, Xtr.shape[1]))
        Kte = gram(Dte, kern, g, Xtr.shape[1])
        for i in idx:
            lam = cands[i]["lam"]
            if loss == "squared":
                s = Kte @ ridge(U, d, yi, len(classes), lam)
            else:
                lr, proj = logistic(U, d, yi, lam, max_iter)
                s = lr.predict_proba(Kte @ proj)
            out[i] = classes[np.argmax(s, axis=1)]
    return out
