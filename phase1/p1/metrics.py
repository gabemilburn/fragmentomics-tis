"""Repeat-level metrics on concatenated held-out predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

PRIMARY = ["top1", "macro_f1"]
SECONDARY = ["top2", "balanced_acc", "auroc"]


def scores(y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None, k: int) -> dict:
    """proba: class probabilities or raw class scores (rank-based metrics only)."""
    out = {"top1": np.mean(pred == y),
           "macro_f1": f1_score(y, pred, average="macro", labels=range(k), zero_division=0),
           "balanced_acc": balanced_accuracy_score(y, pred), "top2": np.nan, "auroc": np.nan}
    if proba is not None and np.isfinite(proba).all():
        top2 = np.argsort(-proba, axis=1, kind="stable")[:, :2]
        out["top2"] = np.mean((top2 == y[:, None]).any(axis=1))
        # macro one-vs-rest: equals sklearn's multiclass 'ovr' for probabilities and also accepts raw class scores (KRR)
        out["auroc"] = np.mean([roc_auc_score(y == c, proba[:, c]) for c in range(k)])
    return out


def per_repeat(pred: pd.DataFrame, keys: list[str], k: int) -> pd.DataFrame:
    """One row per (keys, repeat); requires each repeat to cover every specimen exactly once."""
    pcols = [f"p{i}" for i in range(k)]
    rows = []
    for key, g in pred.groupby(keys + ["repeat"], dropna=False, sort=True):
        assert g.id.is_unique
        proba = g[pcols].to_numpy() if g[pcols].notna().all().all() else None
        rows.append(dict(zip(keys + ["repeat"], key)) | {"n": len(g)} | scores(g.y.to_numpy(), g.pred.to_numpy(), proba, k))
    return pd.DataFrame(rows)


def summarize(rep: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    m = PRIMARY + SECONDARY
    s = rep.groupby(keys, dropna=False, sort=False)[m].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()


def paired(rep: pd.DataFrame, by: str, a, b, keys: list[str]) -> pd.DataFrame:
    """Per-repeat difference (b - a) in each metric, matched on keys and repeat; summarised as mean and SD."""
    m = PRIMARY + SECONDARY
    idx = keys + ["repeat"]
    d = rep[rep[by] == b].set_index(idx)[m] - rep[rep[by] == a].set_index(idx)[m]
    s = d.groupby(keys).agg(["mean", "std"])
    s.columns = [f"{x}_{y}" for x, y in s.columns]
    return s.reset_index().assign(contrast=f"{b}-{a}")
