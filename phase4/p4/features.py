"""The 1,536-column B2 schema (cov_, ratio_, zscore_, chromatin-state and histone coverage) from extraction arrays.

Same definitions as Phase II assembly, with one sparse-bin policy applied at every depth: a bin enters cov_, epi
coverage and the arm statistics only with >= min_bin_fragments raw 100-250 bp fragments, and ratio_ also needs a
non-zero GC-corrected long count. Per-sample scaling uses the defined bins; undefined values stay missing for the
models' fold-local imputation. Arm z-scores use the fixed external ref54 healthy panel for every run.
"""
from functools import cache

import numpy as np
import pandas as pd
from p1 import data as p1data
from p2 import assemble as A

from .config import cfg


@cache
def columns() -> tuple[str, ...]:
    return tuple(p1data.feature_columns("B2"))


def _scaled(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    z = np.full(len(x), np.nan)
    z[ok] = A.scale(x[ok])
    return z


def b2(arrays: dict) -> pd.Series:
    """B2 values for one specimen, in the Phase I column order (NaN = undefined under the sparse-bin policy)."""
    nmin = cfg()["features"]["min_bin_fragments"]
    delfi, epi = A.bins_from_arrays(arrays)
    d = delfi[delfi.feature.notna()].reset_index(drop=True)
    names = d.feature.astype(int).astype(str)
    raw = (d.short + d.long).to_numpy()
    ok = raw >= nmin
    ok_ratio = ok & (d.long_cor > 0).to_numpy()
    ratio = np.divide(d.short_cor, d.long_cor, out=np.zeros(len(d)), where=ok_ratio)
    arms = A.arm_means(raw[ok], d[ok].reset_index(drop=True))
    ref = A.ref54_arm_stats()
    e = epi[epi.feature.notna()]
    ok_e = (e.short + e.long).to_numpy() >= nmin
    return pd.concat([
        pd.Series(_scaled((d.short_cor + d.long_cor).to_numpy(), ok), index="cov_" + names),
        pd.Series(_scaled(ratio, ok_ratio), index="ratio_" + names),
        ((arms - ref["mean"]) / ref["sd"]).add_prefix("zscore_"),
        pd.Series(_scaled((e.short_cor + e.long_cor).to_numpy(), ok_e), index=e.feature.to_numpy()),
    ]).loc[list(columns())]


def manifest() -> pd.DataFrame:
    m = p1data.feature_manifest().set_index("column")
    return m.loc[list(columns()), ["modality"]].reset_index()
