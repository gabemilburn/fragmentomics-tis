"""Outer/inner grouped splits and nested learning-curve subsets."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .data import config


def inner_seed(repeat: int, fold: int) -> int:
    return 1000 + 10 * repeat + fold


def outer_manifest(y: np.ndarray, groups: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    cv = config()["cv"]
    rows = []
    for r, seed in enumerate(cv["repeats"]):
        sgkf = StratifiedGroupKFold(n_splits=cv["outer_folds"], shuffle=True, random_state=seed)
        for f, (_, test) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
            is_test = np.zeros(len(y), bool)
            is_test[test] = True
            rows.append(pd.DataFrame({"id": ids, "patient": groups, "y": y, "repeat": r, "fold": f,
                                      "split": np.where(is_test, "test", "train")}))
    return pd.concat(rows, ignore_index=True)


def outer_splits(manifest: pd.DataFrame):
    """Yield (repeat, fold, train_idx, test_idx) with indices into the specimen table."""
    n = manifest.id.nunique()
    for (r, f), g in manifest.groupby(["repeat", "fold"], sort=True):
        assert len(g) == n
        yield r, f, np.flatnonzero(g.split.to_numpy() == "train"), np.flatnonzero(g.split.to_numpy() == "test")


def inner_splits(y: np.ndarray, groups: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    sgkf = StratifiedGroupKFold(n_splits=config()["cv"]["inner_folds"], shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


def all_classes_everywhere(splits, y: np.ndarray, k: int) -> bool:
    return all(len(np.unique(y[a])) == k and len(np.unique(y[b])) == k for a, b in splits)


def lc_subsets(y: np.ndarray, groups: np.ndarray, train_idx: np.ndarray, seed: int) -> dict[float, np.ndarray]:
    """Nested, per-class patient subsets of an outer training set; returns specimen indices per fraction."""
    rng = np.random.default_rng(seed)
    tr = pd.DataFrame({"idx": train_idx, "patient": groups[train_idx], "y": y[train_idx]})
    patients = tr.drop_duplicates("patient")
    order = {c: rng.permutation(g.patient.to_numpy()) for c, g in patients.groupby("y", sort=True)}
    out = {}
    for frac in config()["experiments"]["C2"]["fractions"]:
        keep = np.concatenate([p[: max(1, round(frac * len(p)))] for p in order.values()])
        out[frac] = np.sort(tr.idx[tr.patient.isin(keep)].to_numpy())
    return out


def verify(manifest: pd.DataFrame, k: int) -> dict:
    """Leakage, class coverage and inner-fold feasibility checks for every outer partition."""
    issues = []
    for r, g in manifest.groupby("repeat"):
        if not (g[g.split == "test"].id.value_counts() == 1).all() or g[g.split == "test"].id.nunique() != manifest.id.nunique():
            issues.append(f"repeat {r}: specimens not tested exactly once")
    y = manifest.drop_duplicates("id").y.to_numpy()
    groups = manifest.drop_duplicates("id").patient.to_numpy()
    for r, f, tr, te in outer_splits(manifest):
        if set(groups[tr]) & set(groups[te]):
            issues.append(f"{r}/{f}: patient leakage")
        if len(np.unique(y[te])) != k or len(np.unique(y[tr])) != k:
            issues.append(f"{r}/{f}: missing class in outer split")
        if not all_classes_everywhere(inner_splits(y[tr], groups[tr], inner_seed(r, f)), y[tr], k):
            issues.append(f"{r}/{f}: inner folds miss a class")
    if issues:
        raise ValueError("\n".join(issues))
    return {"outer_partitions": manifest.groupby(["repeat", "fold"]).ngroups, "issues": 0}
