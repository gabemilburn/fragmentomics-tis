"""One task = (experiment, model, feature set, repeat, fold, pca, fraction): tune, refit, predict once, cache."""
import time
import traceback
import warnings
from dataclasses import asdict, dataclass
from functools import cache

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data, kernels, models, splits

TUNED = {"A", "B", "E1", "E2", "E3", "E4"}


@dataclass(frozen=True)
class Task:
    exp: str
    model: str
    fset: str
    repeat: int
    fold: int
    pca: int | str | None = None   # components, or 'modality' (extension E3b)
    frac: float | None = None

    @property
    def key(self) -> str:
        return f"{self.exp}/{self.model}/{self.fset}_r{self.repeat}_f{self.fold}_p{self.pca}_fr{self.frac}"

    @property
    def path(self):
        return data.out(*root(self.exp), "cache", self.key + ".pkl")


def root(exp: str) -> tuple[str, ...]:
    """Output prefix: Phase I under outputs/, extension experiments (E*) under outputs/extension/."""
    return ("extension",) if exp.startswith("E") else ()


@cache
def dataset(fset: str):
    X, y, pm = data.load(fset)
    return X, y, pm.patient.to_numpy(), pm.id.to_numpy()


@cache
def manifest() -> pd.DataFrame:
    return pd.read_csv(data.out("manifests", "outer_splits.csv"))


def outer_indices(repeat: int, fold: int):
    g = manifest().query("repeat == @repeat and fold == @fold")
    return np.flatnonzero(g.split.to_numpy() == "train"), np.flatnonzero(g.split.to_numpy() == "test")


def fit(name, params, seed, X, y, pca=None, threads=1, fset=None):
    """Fit a pipeline, recording warnings; logistic models get one retry at twice max_iter on non-convergence."""
    log = []
    for attempt in range(2):
        est = models.build(name, params, seed, pca, threads, fset)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            est.fit(X, y)
        nonconv = any(issubclass(x.category, ConvergenceWarning) for x in w)
        log += sorted({f"{x.category.__name__}: {str(x.message)[:120]}" for x in w})
        if not (nonconv and name in models.RETRY_ON_NONCONVERGENCE and attempt == 0):
            return est, log
        base = 3000 if name == "logreg_l2" else 5000
        params = {**params, "max_iter": 2 * base}
        log.append(f"retry: max_iter={2 * base}")
    return est, log


def partition(t: Task):
    """(train, test, seed): saved repeated-CV partitions, or leave-one-out (E4) with seed E4.seed + index."""
    if t.exp == "E4":
        n = len(dataset(t.fset)[1])
        return np.delete(np.arange(n), t.fold), np.array([t.fold]), data.config()["extension"]["E4"]["seed"] + t.fold
    return *outer_indices(t.repeat, t.fold), splits.inner_seed(t.repeat, t.fold)


def kernel_predictions(t: Task, cands, Xa, ya, Xb):
    prep = make_pipeline(VarianceThreshold(0.0), StandardScaler()).fit(Xa)
    loss = "squared" if t.model.startswith("krr") else "logistic"
    return kernels.candidate_predictions(prep.transform(Xa), ya, prep.transform(Xb), cands, loss)


def tune(t: Task, X, y, g, seed):
    cands = models.candidates(t.model)
    folds = splits.inner_splits(y, g, seed)
    scores, log = [], []
    for a, b in folds:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if t.model in models.KERNEL:
                preds = kernel_predictions(t, cands, X[a], y[a], X[b])
            else:
                preds = []
                for c in cands:
                    est, wc = fit(t.model, c, seed, X[a], y[a], t.pca, fset=t.fset)
                    log += wc
                    preds.append(est.predict(X[b]))
        log += sorted({f"{x.category.__name__}: {str(x.message)[:120]}" for x in w})
        scores.append([f1_score(y[b], p, average="macro", zero_division=0) for p in preds])
    scores = np.array(scores).T.tolist()  # candidates x inner folds
    means = np.mean(scores, axis=1)
    best = int(np.argmax(means))  # first maximum = first in saved candidate list
    return cands[best], best, scores, log


def feasible(t: Task, X, y, g, tr, seed, tuned: bool) -> bool:
    """Every PCA block must satisfy k <= min(n_train - 1, non-constant features) on the smallest training set it is fitted to."""
    if t.pca is None:
        return True
    sets = [tr[a] for a, _ in splits.inner_splits(y[tr], g[tr], seed)] if tuned else [tr]
    n = min(map(len, sets))
    return all(k <= min(n - 1, p) for k, p in models.pca_dims(t.pca, t.fset).values())


def selected_params(model: str, repeat: int, fold: int) -> dict:
    """Hyperparameters chosen in Experiment A for this outer fold (used by C1)."""
    return joblib.load(Task("A", model, "B3", repeat, fold).path)["params"]


def run(t: Task, threads: int = 1) -> dict:
    X, y, g, ids = dataset(t.fset)
    tr, te, seed = partition(t)
    k = len(data.config()["classes"])
    rec = asdict(t) | {"status": "ok", "warnings": [], "inner_scores": None, "cand_index": None, "explained_variance": None,
                       "calibrated": None, "tune_s": 0.0, "seed": seed}
    if t.exp == "C2":
        tr = splits.lc_subsets(y, g, tr, seed)[t.frac]
    rec |= {"n_train_specimens": len(tr), "n_train_patients": len(np.unique(g[tr]))}
    tuned = t.exp in TUNED and models.tunable(t.model)
    if not feasible(t, X, y, g, tr, seed, tuned):
        return rec | {"status": "unavailable: pca components > min(n_train-1, n_features) in a " + ("inner" if tuned else "outer") + " training set"}
    if len(np.unique(y[tr])) != k:
        return rec | {"status": "unavailable: missing class in training"}

    t0 = time.perf_counter()
    if tuned:
        params, rec["cand_index"], rec["inner_scores"], w = tune(t, X[tr], y[tr], g[tr], seed)
        rec["warnings"] += w
    elif t.exp == "C1":
        params = selected_params(t.model, t.repeat, t.fold)
    else:
        params = models.candidates(t.model)[0]
    rec["tune_s"] = time.perf_counter() - t0
    rec["params"] = params

    t0 = time.perf_counter()
    est, w = fit(t.model, params, seed, X[tr], y[tr], t.pca, threads, t.fset)
    rec["warnings"] += w
    proba = None
    if t.model in models.CALIBRATED:
        cal_folds = splits.inner_splits(y[tr], g[tr], seed)
        rec["calibrated"] = splits.all_classes_everywhere(cal_folds, y[tr], k)
        if rec["calibrated"]:
            cal = CalibratedClassifierCV(est, method="sigmoid", cv=cal_folds, ensemble=False).fit(X[tr], y[tr])
            proba = cal.predict_proba(X[te])
            assert (cal.classes_ == np.arange(k)).all()
    rec["fit_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if t.model not in models.CALIBRATED:
        proba = est.predict_proba(X[te]) if hasattr(est, "predict_proba") else est.decision_function(X[te])
    pred = np.argmax(proba, axis=1) if proba is not None else est.predict(X[te])
    rec["predict_s"] = time.perf_counter() - t0
    assert (est.classes_ == np.arange(k)).all(), "class order mismatch"
    if t.pca == "modality":
        ct = est[0]
        rec["explained_variance"] = {m: float(ct.named_transformers_[m][-1].explained_variance_ratio_.sum()) for m, *_ in ct.transformers}
    elif t.pca is not None:
        rec["explained_variance"] = float(est.named_steps["pca"].explained_variance_ratio_.sum())
    if t.model == "tabpfn":
        rec["tabpfn_n_estimators"] = est[-1].n_estimators_ if hasattr(est[-1], "n_estimators_") else est[-1].n_estimators
    rec["pred"] = pd.DataFrame({"id": ids[te], "y": y[te], "pred": pred}).join(
        pd.DataFrame(proba if proba is not None else np.full((len(te), k), np.nan), columns=[f"p{i}" for i in range(k)]))
    return rec


def failed_path(t: Task):
    return t.path.with_suffix(".failed.pkl")


def run_cached(t: Task, threads: int = 1) -> str:
    """Successful (or 'unavailable') results are cached; failures are recorded separately and retried on the next run."""
    if t.path.exists():
        return "cached"
    try:
        rec = run(t, threads)
    except Exception as e:
        joblib.dump(asdict(t) | {"status": f"failed: {type(e).__name__}: {e}", "traceback": traceback.format_exc()},
                    failed_path(t))
        return f"failed: {e}"
    joblib.dump(rec, t.path)
    failed_path(t).unlink(missing_ok=True)
    return rec["status"]
