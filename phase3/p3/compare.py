"""Paired comparisons with Phase I models on the same 25 saved outer partitions (patient-level bootstrap)."""
import numpy as np
import pandas as pd

from . import data

PHASE1_PRED = {  # name -> (predictions file, exp, model, fset, pca)
    "Phase I L2 LR (B3)": ("results/predictions.csv.gz", "A", "logreg_l2", "B3", None),
    "Phase I TabPFN-3.5 (B3 PCA-125)": ("extension/results/predictions.csv.gz", "E3", "tabpfn", "B3", "125"),
}


def phase1(name: str) -> pd.DataFrame:
    path, exp, model, fset, pca = PHASE1_PRED[name]
    p = pd.read_csv(data.PHASE1 / "outputs" / path, low_memory=False, dtype={"pca": str})
    p = p[(p.exp == exp) & (p.model == model) & (p.fset == fset) & p.frac.isna()]
    p = p[p.pca.isna()] if pca is None else p[p.pca.astype(str).str.replace(".0", "", regex=False) == pca]
    assert len(p) == 5 * len(data.artemis()[1]), (name, len(p))
    return p


def correct_by_patient(pred: pd.DataFrame) -> pd.Series:
    """Mean correctness of each specimen over the 5 repeats."""
    return (pred.y == pred.pred).groupby(pred.id).mean()


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n=2000, seed=42) -> tuple[float, float, float]:
    """Top-1 difference a - b (pp) with a 95% percentile interval over patient resamples."""
    ca, cb = correct_by_patient(a), correct_by_patient(b)
    d = (ca - cb.reindex(ca.index)).to_numpy()
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(len(d), size=(n, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)
