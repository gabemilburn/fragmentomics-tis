"""Predictors on real folds, the development protocol and the full repeated-CV protocol.

A predictor maps (train_idx, test_idx) into the ARTEMIS cohort to test-row class probabilities; everything it learns
(standardization, PCA, label context) comes from the training rows only.

Development protocol (selection): repeat 0; inside each of its 5 outer training sets, the Phase I 3-fold inner
patient-grouped splits -> 15 inner validations. Selection uses only these inner scores. The repeat-0 outer score is
reported alongside but is not used for selection. Full protocol: all 25 saved outer partitions.
"""
from functools import cache

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from .model import load
from .p1metrics import scores
from .prep import represent

K = data.K


def parse_rep(rep: str) -> tuple[str, str]:
    fs, _, kind = rep.rpartition(":")
    return fs or "B3", kind


def inputs(rep: str, tr: np.ndarray, te: np.ndarray, dev="cuda", cols: np.ndarray | None = None) -> torch.Tensor:
    """Train-local representation of the stacked [train; test] rows: 'pca<k>', 'mpca' (modality-wise) or 'raw',
    optionally on a subset of the raw feature columns. An 'h' prefix (e.g. 'hpca100') scales features by the
    independent healthy reference cohort (z-scores against healthy cfDNA) instead of training-fold SDs."""
    fs, kind = parse_rep(rep)
    X, _, _ = data.artemis(fs)
    healthy = kind.startswith("h")
    if healthy:
        mu, sd = data.healthy_scale(fs)
        X, kind = (X - mu) / sd, kind[1:]
    cols = np.arange(X.shape[1]) if cols is None else cols
    x = torch.tensor(X[np.r_[tr, te]][:, cols], device=dev, dtype=torch.float32)[None]
    if kind == "mpca":
        mod = data.modality(fs)[cols]
        groups = [torch.tensor(np.flatnonzero(mod == m), device=dev) for m in data.MODALITIES if (mod == m).any()]
        ks = [data.MODALITY_PCS[m] for m in data.MODALITIES if (mod == m).any()]
        return represent(x, len(tr), None, groups, ks, scale=not healthy)
    return represent(x, len(tr), None if kind == "raw" else int(kind[3:]), scale=not healthy)


@cache
def _model(path: str, dev="cuda") -> torch.nn.Module:
    return load(path, dev)


class PFNPredictor:
    """Averages class probabilities over n_perm random relabelings of the classes (the first is the identity), with
    flip=True also over random sign flips of the (sign-arbitrary) principal components, and with bags > 0 over random
    subsets of a fraction bag_frac of the raw feature columns (fixed per predictor)."""

    def __init__(self, ckpt, rep="pca50", n_perm=16, bags=0, bag_frac=0.7, flip=False, seed=0, dev="cuda"):
        self.model = _model(str(ckpt), dev) if not isinstance(ckpt, torch.nn.Module) else ckpt
        self.rep, self.dev, self.flip, self.seed = rep, dev, flip, seed
        g = torch.Generator().manual_seed(seed)
        self.perms = torch.stack([torch.arange(K)] + [torch.randperm(K, generator=g) for _ in range(n_perm - 1)]).to(dev)
        P = data.artemis(parse_rep(rep)[0])[0].shape[1]
        rng = np.random.default_rng(seed)
        self.bags = [None] if bags == 0 else [np.sort(rng.permutation(P)[: int(bag_frac * P)]) for _ in range(bags)]

    def __call__(self, tr, te) -> np.ndarray:
        return np.mean([self.predict(inputs(self.rep, tr, te, self.dev, cols), tr) for cols in self.bags], 0)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, tr) -> np.ndarray:
        _, y, _ = data.artemis()
        n, n_te = len(self.perms), x.shape[1] - len(tr)
        y_tr = self.perms[:, torch.tensor(y[tr], device=self.dev)]
        x = x.expand(n, -1, -1)
        if self.flip:
            g = torch.Generator(device=self.dev).manual_seed(self.seed)
            signs = torch.randint(2, (n, 1, x.shape[-1]), generator=g, device=self.dev) * 2 - 1
            x = x * signs.clone().index_fill_(0, torch.tensor([0], device=self.dev), 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(x, y_tr, K)
        p = torch.softmax(logits.float(), -1).gather(2, self.perms[:, None, :].expand(-1, n_te, -1))
        return p.mean(0).cpu().numpy()


class LRPredictor:
    """L2 logistic regression on standardized features at the Phase I reference C (no tuning)."""

    def __init__(self, fs="B3", C=1.0):
        self.fs, self.C = fs, C

    def __call__(self, tr, te):
        X, y, _ = data.artemis(self.fs)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=5000)).fit(X[tr], y[tr])
        return m.predict_proba(X[te])


class TabPFNPredictor:
    """Reference: Phase I's TabPFN-3.5 pipeline (p1.models.build: VarianceThreshold [-> StandardScaler -> PCA-k] ->
    TabPFN, pinned checkpoint and n_estimators), fitted per partition; k is capped at n_train - 1; k=None: unreduced."""

    def __init__(self, k=125, fs="B3", seed=0):
        self.k, self.fs, self.seed = k, fs, seed

    def __call__(self, tr, te):
        from p1.models import build
        X, y, _ = data.artemis(self.fs)
        k = None if self.k is None else min(self.k, len(tr) - 1)
        return build("tabpfn", {}, self.seed, k, fset=self.fs).fit(X[tr], y[tr]).predict_proba(X[te])


class Ensemble:
    def __init__(self, members, weights=None):
        self.members = members
        self.weights = np.ones(len(members)) / len(members) if weights is None else np.asarray(weights)

    def __call__(self, tr, te):
        return sum(w * m(tr, te) for w, m in zip(self.weights, self.members))


def dev_splits():
    for r, f, tr, te in data.outer_folds([0]):
        for j, (a, b) in enumerate(data.inner_folds(r, f, tr)):
            yield ("inner", r, f, j), a, b
        yield ("outer", r, f, -1), tr, te


def full_splits(repeats=range(5)):
    for r, f, tr, te in data.outer_folds(repeats):
        yield ("outer", r, f, -1), tr, te


def loo_splits():
    n = len(data.artemis()[1])
    for i in range(n):
        yield ("loo", 0, i, -1), np.delete(np.arange(n), i), np.array([i])


def predict(predictor, splits) -> pd.DataFrame:
    _, y, pm = data.artemis()
    rows = []
    for (stage, r, f, j), tr, te in splits:
        p = predictor(tr, te)
        d = pd.DataFrame(p, columns=[f"p{c}" for c in range(K)])
        rows.append(d.assign(stage=stage, repeat=r, fold=f, inner=j, id=pm.id.to_numpy()[te], y=y[te], pred=p.argmax(1)))
    return pd.concat(rows, ignore_index=True)


def blend(preds: list[pd.DataFrame], weights=None) -> pd.DataFrame:
    """Weighted mean of class probabilities from aligned prediction tables (same splits, same row order)."""
    pc = [f"p{c}" for c in range(K)]
    w = np.ones(len(preds)) / len(preds) if weights is None else np.asarray(weights) / np.sum(weights)
    out = preds[0].copy()
    for d in preds[1:]:
        assert (d.id.to_numpy() == out.id.to_numpy()).all()
    out[pc] = sum(wi * d[pc].to_numpy() for wi, d in zip(w, preds))
    out["pred"] = out[pc].to_numpy().argmax(1)
    return out


def summary_dev(pred: pd.DataFrame) -> dict:
    inner = pred[pred.stage == "inner"]
    outer = pred[pred.stage == "outer"]
    acc = lambda d: float((d.y == d.pred).mean())  # noqa: E731
    by_split = inner.groupby(["fold", "inner"]).apply(acc, include_groups=False)
    return {"inner_acc": float(by_split.mean()), "inner_acc_se": float(by_split.std() / np.sqrt(len(by_split))),
            "inner_logloss": _logloss(inner), "outer0_acc": acc(outer), "outer0_logloss": _logloss(outer)}


def _logloss(d: pd.DataFrame) -> float:
    p = d[[f"p{c}" for c in range(K)]].to_numpy()
    return float(log_loss(d.y, np.clip(p, 1e-6, 1), labels=range(K)))


def repeat_metrics(d: pd.DataFrame) -> dict:
    p = d[[f"p{c}" for c in range(K)]].to_numpy()
    y, pred = d.y.to_numpy(), d.pred.to_numpy()
    onehot = np.eye(K)[y]
    cm = confusion_matrix(y, pred, labels=range(K))
    recall = cm.diagonal() / cm.sum(1)
    return scores(y, pred, p, K) | {"logloss": float(log_loss(y, np.clip(p, 1e-6, 1), labels=range(K))),
                                    "brier": float(((p - onehot) ** 2).sum(1).mean())} | {
        f"recall_{c}": float(r) for c, r in zip(data.CLASSES, recall)}


def summary_full(pred: pd.DataFrame) -> pd.DataFrame:
    """Phase I convention: metrics on each repeat's concatenated held-out predictions, then mean and SD over repeats."""
    per = pd.DataFrame([repeat_metrics(g) | {"repeat": r} for r, g in pred.groupby("repeat")])
    return per.drop(columns="repeat").agg(["mean", "std"])
