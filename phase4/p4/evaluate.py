"""One task = (run, model, repeat, fold): fit on the partition's training rows, predict its test rows once, cache.

Every model sees the run's full matrix behind the same fold-local median imputer. Conventional models follow Phase I
exactly: candidate lists and estimators from p1.models, inner 3-fold patient-grouped tuning on macro-F1 (first
maximum wins), refit, sigmoid calibration of SVMs on the same inner folds. PFNs, the TEANA-style GBM and the
metadata baselines use the same partitions and inner folds.
"""
import time
import traceback
import warnings
from dataclasses import asdict, dataclass

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from p1 import kernels
from p1 import models as p1m
from p1 import splits as p1s
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from .config import cfg, out

M = cfg()["models"]
PFN = list(M["pfn"]["checkpoints"])
GPU = {"tabpfn", *PFN}
SERIAL = {"teana_gbm"}   # parallel inside the task
COST = {"xgboost": 0, "logreg_enet": 1, "random_forest": 2, "mlp": 3, "klr_auto": 4}


@dataclass(frozen=True)
class Task:
    run: str
    model: str
    repeat: int
    fold: int

    @property
    def path(self):
        return out(self.run, "cache", f"{self.model}_r{self.repeat}_f{self.fold}.pkl")


def roster(run: str) -> list[str]:
    return M["conventional"] + PFN + M["extra"].get(run, [])


def imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", keep_empty_features=True)


def build(name: str, params: dict, seed: int, k: int, threads: int = 1):
    est = p1m.build(name, params, seed, threads=threads)
    if name == "xgboost" and k == 2:
        est[-1].set_params(objective="binary:logistic")
    return make_pipeline(imputer(), est)


def messages(w) -> list[str]:
    return sorted({f"{x.category.__name__}: {str(x.message)[:120]}" for x in w})


def fit(name, params, seed, X, y, k, threads=1):
    """Fit with warnings recorded; logistic models get one retry at twice max_iter on non-convergence (Phase I)."""
    log = []
    for attempt in range(2):
        est = build(name, params, seed, k, threads)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            est.fit(X, y)
        log += messages(w)
        if not (attempt == 0 and name in p1m.RETRY_ON_NONCONVERGENCE
                and any(issubclass(x.category, ConvergenceWarning) for x in w)):
            return est, log
        params = {**params, "max_iter": 2 * (3000 if name == "logreg_l2" else 5000)}
        log.append(f"retry: max_iter={params['max_iter']}")
    return est, log


def inner_predictions(name, cands, seed, Xa, ya, Xb, k) -> tuple[list[np.ndarray], list[str]]:
    if name in p1m.KERNEL:
        prep = make_pipeline(imputer(), VarianceThreshold(0.0), StandardScaler()).fit(Xa)
        loss = "squared" if name.startswith("krr") else "logistic"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            preds = kernels.candidate_predictions(prep.transform(Xa), ya, prep.transform(Xb), list(cands), loss)
        return preds, messages(w)
    preds, log = [], []
    for c in cands:
        est, w = fit(name, c, seed, Xa, ya, k)
        preds.append(est.predict(Xb))
        log += w
    return preds, log


def tune(name, X, y, g, seed, k):
    cands = p1m.candidates(name)
    scores, log = [], []
    for a, b in p1s.inner_splits(y, g, seed):
        preds, w = inner_predictions(name, cands, seed, X[a], y[a], X[b], k)
        scores.append([f1_score(y[b], p, average="macro", zero_division=0) for p in preds])
        log += w
    scores = np.array(scores).T
    best = int(np.argmax(scores.mean(1)))
    return cands[best], {"cand_index": best, "inner_scores": scores.round(4).tolist(), "warnings": log}


def conventional(name, X, y, g, tr, te, seed, k, threads=1) -> tuple[np.ndarray, dict]:
    rec = {"warnings": []}
    params = p1m.candidates(name)[0]
    if p1m.tunable(name):
        params, info = tune(name, X[tr], y[tr], g[tr], seed, k)
        rec |= info
    est, w = fit(name, params, seed, X[tr], y[tr], k, threads)
    rec |= {"params": params, "warnings": rec["warnings"] + w}
    if name in p1m.CALIBRATED:
        folds = p1s.inner_splits(y[tr], g[tr], seed)
        rec["calibrated"] = p1s.all_classes_everywhere(folds, y[tr], k)
        if not rec["calibrated"]:  # Phase I fallback: uncalibrated class predictions, probability metrics NA
            return np.full((len(te), k), np.nan), rec | {"labels": est.predict(X[te])}
        est = CalibratedClassifierCV(est, method="sigmoid", cv=folds, ensemble=False).fit(X[tr], y[tr])
    proba = est.predict_proba(X[te]) if hasattr(est, "predict_proba") else est.decision_function(X[te])
    assert (est.classes_ == np.arange(k)).all(), "class order"
    return proba, rec


def predict(t: Task, ds: data.Dataset, tr, te, seed, threads) -> tuple[np.ndarray, dict]:
    X, y, g, k = ds.X, ds.y, ds.groups, ds.k
    if t.model in M["meta"]:
        return conventional("logreg_l2", ds.meta(M["meta"][t.model]), y, g, tr, te, seed, k, threads)
    if t.model in PFN:
        from . import pfn
        imp = imputer().fit(X[tr])
        return pfn.predict(t.model, imp.transform(X[tr]), y[tr], imp.transform(X[te]), k)
    if t.model == "teana_gbm":
        from . import teana
        return teana.predict(X, y, g, tr, te, seed, k, threads)
    return conventional(t.model, X, y, g, tr, te, seed, k, threads)


def run(t: Task, threads: int = 1) -> dict:
    ds = data.load(t.run)
    tr, te = ds.partition(t.repeat, t.fold)
    seed = p1s.inner_seed(t.repeat, t.fold)
    t0 = time.perf_counter()
    proba, rec = predict(t, ds, tr, te, seed, threads)
    labels = rec.pop("labels", None)
    pred = pd.DataFrame(proba, columns=[f"p{c}" for c in range(ds.k)])
    pred.insert(0, "pred", proba.argmax(1) if labels is None else labels)
    pred.insert(0, "y", ds.y[te])
    pred.insert(0, "id", ds.specimens.id.to_numpy()[te])
    return asdict(t) | rec | {"status": "ok", "seed": seed, "n_train": len(tr), "n_test": len(te),
                              "runtime_s": round(time.perf_counter() - t0, 2), "pred": pred}


def run_cached(t: Task, threads: int = 1) -> str:
    """Results are cached; failures are written beside them and retried on the next run."""
    if t.path.exists():
        return "cached"
    failed = t.path.with_suffix(".failed.pkl")
    try:
        rec = run(t, threads)
    except Exception as e:
        joblib.dump(asdict(t) | {"status": f"failed: {e!r}", "traceback": traceback.format_exc()}, failed)
        return f"failed: {e!r}"
    joblib.dump(rec, t.path)
    failed.unlink(missing_ok=True)
    return "ok"


def run_all(runs: list[str], models: list[str] | None, workers: int):
    tasks = [Task(r, m, rep, f) for r in runs for m in (models or roster(r)) if m in roster(r)
             for rep, f in data.load(r).partitions()]
    todo = [t for t in tasks if not t.path.exists()]
    cpu = sorted((t for t in todo if t.model not in GPU | SERIAL), key=lambda t: COST.get(t.model, 9))
    t0 = time.time()
    status = Parallel(n_jobs=workers, verbose=5)(delayed(run_cached)(t) for t in cpu)
    status += [run_cached(t, workers) for t in todo if t.model in GPU | SERIAL]
    print(f"{runs}: {len(todo)} tasks in {time.time() - t0:.0f}s -> {pd.Series(status).value_counts().to_dict()}")
