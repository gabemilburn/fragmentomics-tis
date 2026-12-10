"""Benchmark datasets. `prepare(run)` writes outputs/<run>/data/ (features, specimens, outer partitions, feature
manifest, QC); `load(run)` reads them back as a Dataset. Every partition table lists each specimen once per
(repeat, fold) with split = train | test; outer splits are patient-disjoint."""
import json
from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from p1 import data as p1data
from p1 import splits as p1splits
from p2 import assemble as A

from . import cohorts, features, thin
from .config import cfg, out

P1_SPLITS = p1data.ROOT / "outputs/manifests/outer_splits.csv"


@dataclass(frozen=True)
class Dataset:
    run: str
    X: np.ndarray
    specimens: pd.DataFrame
    classes: tuple[str, ...]
    splits: pd.DataFrame
    columns: tuple[str, ...]

    @property
    def y(self) -> np.ndarray:
        return self.specimens.y.to_numpy()

    @property
    def groups(self) -> np.ndarray:
        return self.specimens.patient.to_numpy()

    @property
    def k(self) -> int:
        return len(self.classes)

    def partition(self, repeat: int, fold: int) -> tuple[np.ndarray, np.ndarray]:
        g = self.splits[(self.splits.repeat == repeat) & (self.splits.fold == fold)]
        index = pd.Index(self.specimens.id)
        return tuple(np.sort(index.get_indexer(g.id[g.split == s])) for s in ("train", "test"))

    def partitions(self) -> list[tuple[int, int]]:
        return sorted(self.splits.groupby(["repeat", "fold"]).groups)

    def meta(self, cols: list[str]) -> np.ndarray:
        return self.specimens[cols].to_numpy(np.float64)


def spec(run: str) -> dict:
    return cfg()["runs"][run]


def arrays(entry: str, depth) -> dict:
    if depth == "full":
        return A.load(entry)
    with np.load(thin.seed_dir(depth) / entry / "stats.npz") as z:
        return {k: z[k] for k in z.files}


def run_meta(entry: str, depth) -> dict:
    return A.meta(entry) if depth == "full" else json.load(open(thin.seed_dir(depth) / entry / "meta.json"))


def b2_specimen(entry: str, depth) -> pd.Series:
    return features.b2(arrays(entry, depth))


def b2_matrix(entries, depth, workers: int = 16) -> pd.DataFrame:
    rows = Parallel(n_jobs=workers)(delayed(b2_specimen)(e, depth) for e in entries)
    return pd.DataFrame(rows, index=pd.Index(entries, name="entry"))


def coded(s: pd.DataFrame, classes) -> pd.DataFrame:
    return s.assign(y=pd.Categorical(s.label, categories=classes).codes.astype(int))


def cv_splits(s: pd.DataFrame, k: int, saved: pd.DataFrame | None = None) -> pd.DataFrame:
    """Repeated stratified patient-grouped outer folds: the saved Phase I partitions restricted to these specimens,
    or new ones with the Phase I protocol (5 x 5, seeds 42-46). Verified with Phase I's leakage and class checks."""
    man = (p1splits.outer_manifest(s.y.to_numpy(), s.patient.to_numpy(), s.id.to_numpy()) if saved is None else
           saved[saved.id.isin(s.id)].drop(columns=["patient", "y"]).merge(s[["id", "patient", "y"]], on="id"))
    order = pd.Series(np.arange(len(s)), index=s.id)
    man = man.assign(o=man.id.map(order)).sort_values(["repeat", "fold", "o"]).drop(columns="o").reset_index(drop=True)
    p1splits.verify(man, k)
    return man[["id", "patient", "y", "repeat", "fold", "split"]]


def build(run: str) -> tuple[pd.DataFrame | None, pd.DataFrame, tuple, pd.DataFrame]:
    """(features indexed by specimen id or None when read in place, specimens, classes, splits)."""
    c = spec(run)
    if c["cohort"] == "cristiano":
        s = cohorts.cristiano()
        classes = tuple(p1data.config()["classes"])
        X = b2_matrix(s.entry, c["depth"]).set_axis(s.id)
        s = s.assign(fragments=[run_meta(e, c["depth"])["rows"] for e in s.entry])
        s = coded(s, classes)
        return X, s, classes, cv_splits(s, len(classes), pd.read_csv(P1_SPLITS))
    if c["cohort"] == "adalsteinsson":
        s = cohorts.adalsteinsson()
        classes = ("Breast", "Prostate")
        X = b2_matrix(s.entry, "full").set_axis(s.id)
        s = coded(s.assign(fragments=[run_meta(e, "full")["rows"] for e in s.entry]), classes)
        s["log10_fragments"] = np.log10(s.fragments)
        return X, s, classes, cv_splits(s, len(classes))
    _, s = cohorts.bie()
    classes = tuple(sorted(s.label.unique()))
    s = coded(s, classes)
    sp = s[["id", "patient", "y"]].assign(repeat=0, fold=0, split=np.where(s.test, "test", "train"))
    return None, s, classes, sp


def prepare(run: str) -> dict:
    X, s, classes, sp = build(run)
    d = lambda f: out(run, "data", f)
    if X is not None:
        X.to_parquet(d("features.parquet"))
        features.manifest().to_csv(d("feature_manifest.csv"), index=False)
    s.to_csv(d("specimens.csv"), index=False)
    sp.to_csv(d("splits.csv"), index=False)
    qc = {"run": run, "classes": list(classes), "n_specimens": len(s), "n_patients": int(s.patient.nunique()),
          "class_counts": s.label.value_counts().to_dict(),
          "split_counts": sp.groupby(["repeat", "split"]).size().unstack().iloc[0].to_dict()}
    if X is not None:
        miss = X.isna()
        qc |= {"n_features": X.shape[1], "missing_values": int(miss.to_numpy().sum()),
               "specimens_with_missing": int(miss.any(axis=1).sum()),
               "missing_by_modality": miss.sum().groupby(features.manifest().set_index("column").modality).sum().to_dict(),
               "fragments": s.fragments.describe().round(0).to_dict(),
               "specimens_below_thinning_target": int((s.fragments < thin.target()).sum())}
    json.dump(qc, open(d("qc.json"), "w"), indent=1, default=int)
    return qc


@cache
def load(run: str) -> Dataset:
    d = lambda f: out(run, "data", f)
    s = pd.read_csv(d("specimens.csv"))
    classes = tuple(json.load(open(d("qc.json")))["classes"])
    if spec(run)["cohort"] == "bie":
        X = cohorts.bie()[0].loc[s.id]
    else:
        X = pd.read_parquet(d("features.parquet")).loc[s.id]
    return Dataset(run, X.to_numpy(np.float64), s, classes, pd.read_csv(d("splits.csv")), tuple(X.columns))
