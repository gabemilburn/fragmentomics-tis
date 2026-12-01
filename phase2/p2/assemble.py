"""Feature assembly from the extraction cache alone (no fragment files).

B1/B2 follow PlasmaTools.lucas + reproduce_lucas_wflow (03-bin_corrected.r, 04-getZscores.r, 05-getCoverage.r) and
ARTEMIS 05_epi_pipeline (x1_bin_corrected.r, x2_aggregate_matrix.r):
  weight[chr, gc] = target55[chr, gc] / n[chr, gc]  (n = retained fragments of all widths; fragments in strata without
                                                     a target are dropped, also from raw counts)
  short = width 100-150, long = 151-250, counted for fragments lying within a bin
  cov_  = per-sample z-scale of (short.cor + long.cor) over the 473 autosomal kept bins
  ratio_ = per-sample z-scale of short.cor / long.cor
  zscore_ = arm mean of LOESS-GC-adjusted log2 raw (short + long) coverage, centred, vs a healthy reference panel
  states_/histone = per-sample z-scale of (short.cor + long.cor) over the 551 kept epigenetic bins
"""
import json
from functools import cache

import numpy as np
import pandas as pd
from skmisc.loess import loess

from . import reference as ref
from .config import cfg, path

LC = list(cfg()["length_classes"])
SHORT, LONG = [LC.index("short")], [LC.index("long_a"), LC.index("long_b")]
ARMS = ["1p", "1q", "2p", "2q", "3p", "3q", "4p", "4q", "5p", "5q", "6p", "6q", "7p", "7q", "8p", "8q", "9p", "9q",
        "10p", "10q", "11p", "11q", "12p", "12q", "13q", "14q", "15q", "16p", "16q", "17p", "17q", "18p", "18q",
        "19p", "19q", "20p", "20q", "21q", "22q"]


def cache_dir(entry: str):
    return path("cache") / entry


def load(entry: str) -> dict:
    with np.load(cache_dir(entry) / "stats.npz") as z:
        return {k: z[k] for k in z.files}


def meta(entry: str) -> dict:
    return json.load(open(cache_dir(entry) / "meta.json"))


def gc_weights(n_cgw: np.ndarray, target: np.ndarray) -> np.ndarray:
    """[chrom, gc] weights; NaN marks dropped strata."""
    n = n_cgw.sum(axis=2).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = target / n
    w[~np.isfinite(w)] = np.nan
    return w


def region_counts(counts: np.ndarray, cidx: np.ndarray, w: np.ndarray) -> pd.DataFrame:
    """Raw and GC-weighted short/long counts per region (counts: [region, length class, gc])."""
    W = w[cidx]                                          # [region, gc]
    valid = ~np.isnan(W)
    Wz = np.nan_to_num(W)
    c = counts.astype(np.float64)
    return pd.DataFrame({
        "short": (c[:, SHORT].sum(1) * valid).sum(1), "long": (c[:, LONG].sum(1) * valid).sum(1),
        "short_cor": (c[:, SHORT].sum(1) * Wz).sum(1), "long_cor": (c[:, LONG].sum(1) * Wz).sum(1),
        "all_raw": c.sum((1, 2)), "dropped_gc": (c.sum(1) * ~valid).sum(1)})


def scale(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std(ddof=1)


def sample_bins(entry: str, target: str = "target55") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-bin raw/corrected counts for DELFI 5 Mb and epigenetic bins (all bins, with keep flags)."""
    a = load(entry)
    w = gc_weights(a["n_cgw"], ref.gc_target(target))
    out = []
    for bins, key in ((ref.delfi_bins(), "delfi"), (ref.epi_bins(), "epi")):
        rc = region_counts(a[key], bins.cidx.to_numpy(), w)
        out.append(pd.concat([bins.reset_index(drop=True), rc], axis=1))
    return tuple(out)


# --- arm z-scores (04-getZscores.r / PlasmaTools.lucas countAndNormalize, gcCorrectLoess, getArmMeans) -------------

def gc_correct_loess(counts_mult: np.ndarray, gc: np.ndarray) -> np.ndarray:
    upper = np.quantile(counts_mult, 0.99)
    tp = (counts_mult > 0) & (counts_mult < upper)
    inc = np.r_[np.flatnonzero(gc == gc.min()), np.flatnonzero(gc == gc.max())]
    x, y = np.r_[gc[inc], gc[tp]], np.r_[counts_mult[inc], counts_mult[tp]]
    first = loess(x, y, span=0.75, degree=2)
    first.fit()
    grid = np.arange(gc.min(), gc.max() + 1e-12, 0.001)
    final = loess(grid, first.predict(grid).values, span=0.75, degree=2)
    final.fit()
    return final.predict(gc).values


def arm_means(cov: np.ndarray, bins: pd.DataFrame) -> pd.Series:
    """Pre-reference arm statistic for one sample over the 473 autosomal kept bins (bins ordered as features)."""
    width = (bins.end - bins.start + 1).to_numpy()
    mult = np.log2(cov * width / (width - bins["filtered.bases"].to_numpy()) + 1)
    adj = mult - gc_correct_loess(mult, bins.gc.to_numpy())
    adj = adj - np.median(adj)
    arms = pd.Series(adj).groupby(bins.arm.to_numpy()).mean()
    return (arms - arms.mean()).reindex(ARMS)


@cache
def ref54_arm_stats() -> pd.DataFrame:
    """Healthy reference (LUCAS ref54 panel, PlasmaToolsHiseq.hg19) arm means: mean and sd per arm."""
    r = ref.ref54_bins()
    r = r[r.chr != "chrX"]
    fb = ref.delfi_bins().set_index(["chr", "start"])["filtered.bases"]
    arms = {i: arm_means((g.short + g.long).to_numpy(),
                         g.assign(**{"filtered.bases": fb.loc[list(zip(g.chr, g.start))].to_numpy()}).reset_index(drop=True))
            for i, g in r.groupby("id")}
    a = pd.DataFrame(arms).T
    return pd.DataFrame({"mean": a.mean(), "sd": a.std(ddof=1)})


def b1_sample(entry: str) -> dict[str, pd.Series]:
    """Pre-reference B1 pieces for one sample: cov_, ratio_ (final) and arm means (needs a reference for zscore_)."""
    delfi, epi = sample_bins(entry)
    d = delfi[delfi.feature.notna()].reset_index(drop=True)
    names = d.feature.astype(int).astype(str)
    cov = pd.Series(scale((d.short_cor + d.long_cor).to_numpy()), index="cov_" + names)
    ratio = pd.Series(scale((d.short_cor / d.long_cor).to_numpy()), index="ratio_" + names)
    arms = arm_means((d.short + d.long).to_numpy(), d)
    e = epi[epi.feature.notna()]
    epi_cov = pd.Series(scale((e.short_cor + e.long_cor).to_numpy()), index=e.feature.to_numpy())
    return {"cov": cov, "ratio": ratio, "arm": arms.rename(lambda a: f"armmean_{a}"), "epi": epi_cov}


def zscores(arm_means_df: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    a = arm_means_df.copy()
    a.columns = [c.replace("armmean_", "") for c in a.columns]
    return ((a - stats["mean"]) / stats["sd"]).add_prefix("zscore_")
