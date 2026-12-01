"""Model factory: candidate lists and fold-local preprocessing pipelines."""
import itertools
from functools import cache

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import data, kernels
from .data import config

KERNEL = {f"{f}_{k}" for f in ("krr", "klr") for k in ("linear", "rbf", "laplacian", "auto")}
CALIBRATED = {"svm_rbf", "svm_rbf_wide", "svm_linear"}
SCALED = {"logreg_l2", "logreg_enet", "mlp"} | CALIBRATED | KERNEL
RETRY_ON_NONCONVERGENCE = {"logreg_l2", "logreg_enet"}
GPU = {"tabpfn"}


class GammaScaledSVC(ClassifierMixin, BaseEstimator):
    """RBF SVC with gamma = gamma_mult / (p * Var(X)) computed on the data it is fitted on (sklearn's 'scale' times a multiplier)."""

    def __init__(self, C=1.0, gamma_mult=1.0):
        self.C = C
        self.gamma_mult = gamma_mult

    def fit(self, X, y):
        self.gamma_ = self.gamma_mult / (X.shape[1] * X.var())
        self.svc_ = SVC(kernel="rbf", C=self.C, gamma=self.gamma_).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict(self, X):
        return self.svc_.predict(X)


def _estimator(name: str, p: dict, seed: int, threads: int):
    match name:
        case "majority":
            return DummyClassifier(strategy="prior")
        case "logreg_l2":
            return LogisticRegression(l1_ratio=0.0, solver="lbfgs", max_iter=p.get("max_iter", 3000), C=p["C"])
        case "logreg_enet":
            return LogisticRegression(solver="saga", max_iter=p.get("max_iter", 5000), tol=1e-3, C=p["C"],
                                      l1_ratio=p["l1_ratio"], random_state=seed)
        case "svm_rbf" | "svm_rbf_wide":
            return GammaScaledSVC(C=p["C"], gamma_mult=p["gamma_mult"])
        case "svm_linear":
            return SVC(kernel="linear", C=p["C"])
        case "random_forest":
            return RandomForestClassifier(n_estimators=300, bootstrap=True, criterion="gini", random_state=seed,
                                          n_jobs=threads, **p)
        case "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist", subsample=0.8,
                                 colsample_bytree=0.8, reg_alpha=0, random_state=seed, n_jobs=threads, **p)
        case "catboost":
            from catboost import CatBoostClassifier
            return CatBoostClassifier(loss_function="MultiClass", task_type="CPU", verbose=False,
                                      allow_writing_files=False, random_seed=seed, thread_count=threads, **p)
        case "mlp":
            return MLPClassifier(hidden_layer_sizes=tuple(p["hidden_layer_sizes"]), activation="relu", solver="adam",
                                 batch_size=32, max_iter=300, early_stopping=False, random_state=seed,
                                 alpha=p["alpha"], learning_rate_init=p["learning_rate_init"])
        case "tabpfn":
            return _tabpfn(seed)
        case _ if name in KERNEL:
            cls = kernels.KernelRidgeClassifier if name.startswith("krr") else kernels.KernelLogisticClassifier
            return cls(**p)
    raise KeyError(name)


def _tabpfn(seed: int):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    cfg = config()["models"]["tabpfn"]
    return TabPFNClassifier.create_default_for_version(ModelVersion(cfg["model_version"]), n_estimators=cfg["n_estimators"],
                                                       device="cuda", random_state=seed)


def modality_pca(fset: str) -> ColumnTransformer:
    """Separate VarianceThreshold -> StandardScaler -> PCA per modality (fixed allocation), scores concatenated."""
    m = data.feature_manifest()
    m = m[m[fset]].reset_index(drop=True)
    return ColumnTransformer([(mod, make_pipeline(VarianceThreshold(0.0), StandardScaler(), PCA(n_components=k, whiten=False, svd_solver="full")),
                               m.index[m.modality == mod].to_numpy())
                              for mod, k in config()["extension"]["E3"]["modality_pcs"].items() if (m.modality == mod).any()])


def pca_dims(pca, fset: str) -> dict[str, tuple[int, int]]:
    """Requested components and available features per PCA block (one block unless modality-wise)."""
    if pca == "modality":
        m = data.feature_manifest()
        sizes = m[m[fset]].modality.value_counts()
        return {mod: (k, sizes[mod]) for mod, k in config()["extension"]["E3"]["modality_pcs"].items() if mod in sizes}
    return {"all": (pca, len(data.feature_columns(fset)))}


def build(name: str, params: dict, seed: int, pca=None, threads: int = 1, fset: str | None = None):
    """[VarianceThreshold -> StandardScaler (scaled models) | VarianceThreshold -> StandardScaler -> PCA | modality-wise PCA]
    -> estimator, all fitted fold-locally."""
    if pca == "modality":
        steps = [modality_pca(fset)]
    elif pca is not None:
        steps = [VarianceThreshold(0.0), StandardScaler(), PCA(n_components=pca, whiten=False, svd_solver="full")]
    else:
        steps = [VarianceThreshold(0.0)] + ([StandardScaler()] if name in SCALED else [])
    return make_pipeline(*steps, _estimator(name, params, seed, threads))


def spec(name: str) -> dict:
    return {**config()["models"], **config()["extension"]["models"]}[name]


@cache
def candidates(name: str) -> tuple[dict, ...]:
    """Phase I: reference first, then up to max_candidates-1 others sampled without replacement (seed 2026).
    Extension: the full grid (reference first if defined, then Cartesian order); 'union' concatenates other models' lists."""
    cfg = spec(name)
    if "union" in cfg:
        return tuple(c for m in cfg["union"] for c in candidates(m))
    ref = cfg.get("reference")
    if "grid" not in cfg:
        return (ref,)
    keys = list(cfg["grid"])
    grid = [dict(zip(keys, v)) for v in itertools.product(*cfg["grid"].values())]
    if ref is None:
        return tuple(grid)
    others = [g for g in grid if g != ref]
    assert len(others) == len(grid) - 1, f"{name}: reference not in grid"
    k = config()["cv"]["max_candidates"] - 1
    if name in config()["models"] and len(others) > k:
        rng = np.random.default_rng(config()["cv"]["candidate_seed"])
        others = [others[i] for i in rng.choice(len(others), size=k, replace=False)]
    return (ref, *others)


def tunable(name: str) -> bool:
    return len(candidates(name)) > 1
