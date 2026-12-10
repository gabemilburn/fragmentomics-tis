"""TEANA-Top-style reference for Bie: one gradient-boosting model per class (one-vs-rest), each tuned on its inner-fold
ROC AUC over the TEANA-Top.R gbm grid, refitted on all training rows; the class with the largest one-vs-rest
probability is predicted (stat.TEANA.top.R). Probabilities are the one-vs-rest outputs renormalised to sum to one.
gbm's interaction.depth d grows trees with d splits, i.e. d + 1 leaves (best-first), with bag.fraction 0.5."""
import itertools

import numpy as np
from joblib import Parallel, delayed
from p1 import splits as p1s
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

from .config import cfg

C = cfg()["models"]["teana_gbm"]


def candidates() -> list[dict]:
    return [dict(zip(C["grid"], v)) for v in itertools.product(*C["grid"].values())]


def gbm(p: dict, seed: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                      max_leaf_nodes=p["interaction_depth"] + 1, max_depth=None,
                                      min_samples_leaf=p["min_samples_leaf"], subsample=C["subsample"],
                                      random_state=seed)


def score(p, seed, Xa, ya, Xb, yb) -> float:
    return roc_auc_score(yb, gbm(p, seed).fit(Xa, ya).predict_proba(Xb)[:, 1])


def predict(X, y, g, tr, te, seed, k, threads) -> tuple[np.ndarray, dict]:
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[tr])
    Xtr, Xte, ytr = imp.transform(X[tr]), imp.transform(X[te]), y[tr]
    folds = p1s.inner_splits(ytr, g[tr], seed)
    cands = candidates()
    jobs = [(c, p, a, b) for c in range(k) for p in cands for a, b in folds]
    auc = Parallel(n_jobs=threads)(delayed(score)(p, seed, Xtr[a], ytr[a] == c, Xtr[b], ytr[b] == c)
                                    for c, p, a, b in jobs)
    auc = np.array(auc).reshape(k, len(cands), len(folds))
    best = [cands[i] for i in auc.mean(2).argmax(1)]
    P = np.column_stack(Parallel(n_jobs=threads)(delayed(lambda c: gbm(best[c], seed).fit(Xtr, ytr == c)
                                                         .predict_proba(Xte)[:, 1])(c) for c in range(k)))
    return P / P.sum(1, keepdims=True), {"params": best, "inner_auc": auc.mean(2).max(1).round(4).tolist()}
