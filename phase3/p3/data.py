"""ARTEMIS TOO cohort (via Phase I loaders and saved partitions) and the independent reference pool."""
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT.parent / "phase1"
sys.path.insert(0, str(PHASE1))
from p1 import data as p1data  # noqa: E402
from p1.splits import inner_seed, inner_splits  # noqa: E402

CLASSES = p1data.config()["classes"]
K = len(CLASSES)
MODALITIES = ["cov", "ratio", "zscore", "states", "histone", "repeat"]
MODALITY_PCS = {"cov": 25, "ratio": 25, "zscore": 10, "states": 25, "histone": 15, "repeat": 25}  # Phase I E3 allocation
REF_COHORTS = {  # same 2,322 ARTEMIS features; none of these specimens or patients is in the TOO cohort
    "cristiano_detection_healthy": "Multi_Cancer_Detection/Cohorts/Cristiano_Train.csv",
    "lucas_train": "Lung_Detection/Cohorts/LUCAS_Train.csv",
    "lucas_test": "Lung_Detection/Cohorts/LUCAS_Test.csv",
    "liver_risk": "Liver_Detection/Cohorts/Liver_Risk_Train.csv",
}
OUT = ROOT / "outputs"
STORE = Path("/home/ubuntu/fragmentomics/p3_store")  # checkpoints and prior dumps, outside git


@cache
def manifest() -> pd.DataFrame:
    return p1data.feature_manifest()


def columns(feature_set: str = "B3") -> list[str]:
    return p1data.feature_columns(feature_set)


def modality(feature_set: str = "B3") -> np.ndarray:
    m = manifest().set_index("column").modality
    return m.loc[columns(feature_set)].to_numpy()


@cache
def artemis(feature_set: str = "B3") -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    X, y, pm = p1data.load(feature_set)
    return X.astype(np.float32), y, pm


@cache
def reference(feature_set: str = "B3") -> tuple[np.ndarray, pd.DataFrame]:
    """Independent specimens (healthy and non-TOO cancers) with the same features. Labels are kept only as metadata."""
    _, _, pm = artemis()
    too_patients = set(pm.patient)
    ref = pd.read_csv(p1data.path("delfi_reference"))[["WGS ID", "Patient"]].rename(columns={"WGS ID": "id", "Patient": "patient"})
    base = Path(p1data.config()["paths"]["artemis"]) / "code/cfDNA_Models"
    frames = []
    for name, rel in REF_COHORTS.items():
        d = pd.read_csv(base / rel, index_col=0)
        if name.startswith("cristiano"):
            d = d[d.type == "healthy"]
        frames.append(d.copy())
        frames[-1]["cohort"] = name
    d = pd.concat(frames, ignore_index=True).drop_duplicates("id")
    d = d.merge(ref, on="id", how="left")
    assert not d.id.isin(pm.id).any() and not d.patient.isin(too_patients).any()
    X = d[columns(feature_set)].to_numpy(np.float32)
    assert np.isfinite(X).all()
    return X, d[["id", "cohort", "type"]].reset_index(drop=True)


@cache
def healthy_scale(feature_set: str = "B3") -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and SD of the independent healthy reference specimens (n = 984)."""
    x, meta = reference(feature_set)
    h = x[(meta.type == "healthy").to_numpy()]
    return h.mean(0), h.std(0) + 1e-6


@cache
def outer_manifest() -> pd.DataFrame:
    return pd.read_csv(PHASE1 / "outputs/manifests/outer_splits.csv")


def outer_folds(repeats=range(5)):
    """Yield (repeat, fold, train_idx, test_idx) from the saved Phase I partitions."""
    m = outer_manifest()
    for (r, f), g in m.groupby(["repeat", "fold"], sort=True):
        if r in repeats:
            s = g.split.to_numpy()
            yield r, f, np.flatnonzero(s == "train"), np.flatnonzero(s == "test")


def inner_folds(repeat: int, fold: int, train_idx: np.ndarray):
    """Phase I inner 3-fold patient-grouped splits of an outer training set, as indices into the full cohort."""
    _, y, pm = artemis()
    groups = pm.patient.to_numpy()
    for a, b in inner_splits(y[train_idx], groups[train_idx], inner_seed(repeat, fold)):
        yield train_idx[a], train_idx[b]
