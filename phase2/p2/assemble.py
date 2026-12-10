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
    return bins_from_arrays(load(entry), target)


def bins_from_arrays(a: dict, target: str = "target55") -> tuple[pd.DataFrame, pd.DataFrame]:
    """sample_bins on extraction arrays already in memory (e.g. from another cache)."""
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


# --- cohort-wide assembly ---------------------------------------------------------------------------------------

def mds(counts: np.ndarray) -> np.ndarray:
    """Normalized 4-mer Shannon entropy per row; NaN for rows without valid endpoints."""
    tot = counts.sum(-1, keepdims=True).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = counts / tot
        h = -np.where(p > 0, p * np.log(p), 0).sum(-1) / np.log(256)
    return np.where(tot[..., 0] > 0, h, np.nan)


def coarse_motif(motif: np.ndarray, factor: int = 10) -> tuple[np.ndarray, list[str]]:
    """Aggregate the 500 kb motif grid to 5 Mb (both aligned at 0 within each chromosome)."""
    off, _ = ref.motif_bins()
    blocks, names = [], []
    for c, chrom in enumerate(ref.CHROMS):
        m = motif[off[c]:off[c + 1]]
        n = -(-len(m) // factor)
        blocks.append(np.add.reduceat(m, np.arange(0, len(m), factor), axis=0))
        names += [f"{chrom}:{i * factor * cfg()['motif_bin']}" for i in range(n)]
    return np.concatenate(blocks), names


def fine_names() -> list[str]:
    off, _ = ref.motif_bins()
    return [f"{chrom}:{i * cfg()['motif_bin']}" for c, chrom in enumerate(ref.CHROMS) for i in range(off[c + 1] - off[c])]


def sample_products(entry: str) -> dict:
    a, m = load(entry), meta(entry)
    b1 = b1_sample(entry)
    delfi, epi = sample_bins(entry)
    n = a["n_cgw"]
    width = n.sum((0, 1)).astype(np.int64)
    w = np.arange(width.size)
    gcd = n.sum((0, 2)).astype(np.float64)
    m5, _ = coarse_motif(a["motif"])
    lo, hi = 50, 350
    lc = {k: width[v[0]:v[1] + 1].sum() for k, v in cfg()["length_classes"].items()}
    canon = sum(m["excluded"][k] for k in ("mapq_lt_min", "width_gt_max", "width_le_0")) + m["retained"]
    qc = {"entry": entry, "rows": m["rows"], "retained": m["retained"], **{f"excl_{k}": v for k, v in m["excluded"].items()},
          "frac_mapq_ge30_canonical": a["mapq_hist"][30:].sum() / max(a["mapq_hist"].sum(), 1),
          "canonical_rows": canon, "median_width": int(np.searchsorted(np.cumsum(width), width.sum() / 2)),
          "mean_width": (w * width).sum() / width.sum(), "frac_lt100": lc["ultrashort"] / width.sum(),
          "short_long_ratio": lc["short"] / (lc["long_a"] + lc["long_b"]),
          "mean_frag_gc": (np.arange(gcd.size) * gcd).sum() / gcd.sum(),
          "depth_proxy_x": (w * width).sum() / ref.chrom_sizes().sum(),
          "frac_dropped_gc_target": delfi.dropped_gc.sum() / delfi.all_raw.sum(),
          "zero_delfi_kept_bins": int((delfi[delfi.feature.notna()].short + delfi[delfi.feature.notna()].long == 0).sum()),
          "zero_epi_kept_bins": int((epi[epi.feature.notna()].short + epi[epi.feature.notna()].long == 0).sum()),
          "motif_invalid_frac": a["motif_invalid"].sum() / (a["motif"].sum() + a["motif_invalid"].sum()),
          "chrY_rows": m["contig_counts"].get("chrY", 0), "chrM_rows": m["contig_counts"].get("chrM", 0),
          **{f"n_{c}": int(v) for c, v in zip(ref.CHROMS, n.sum((1, 2)))},
          "runtime_s": m["runtime_s"], "peak_rss_mb": m["peak_rss_mb"], "config_hash": m["config_hash"]}
    motif = a["motif"].sum(0)
    return {"qc": qc, "b1": pd.concat([b1["cov"], b1["ratio"], b1["arm"]]), "epi": b1["epi"],
            "delfi_bins": delfi[["short", "long", "short_cor", "long_cor", "all_raw", "dropped_gc"]].to_numpy(np.float64),
            "epi_bins": epi[["short", "long", "short_cor", "long_cor", "all_raw", "dropped_gc"]].to_numpy(np.float64),
            "length": np.r_[width[:lo].sum(), width[lo:hi + 1], width[hi + 1:].sum()],
            "motif": np.r_[motif, a["motif_invalid"].ravel()],
            "mds_5mb": mds(m5), "mds_500kb": mds(a["motif"]), "mds_global": mds(motif[None])[0]}


def build_all(entries: list[str], workers: int = 8) -> dict[str, pd.DataFrame]:
    """Assemble all feature families from cache for the given entries; writes features/ (small) and features/large/."""
    from joblib import Parallel, delayed

    from .config import out
    prods = Parallel(n_jobs=workers)(delayed(sample_products)(e) for e in entries)
    idx = pd.Index(entries, name="entry")
    lo, hi = 50, 350
    motif_cols = [f"{''.join(k)}" for k in __import__("itertools").product("ACGT", repeat=cfg()["motif_k"])]
    _, coarse = coarse_motif(np.zeros((ref.motif_bins()[1], 1)))
    tables = {
        "qc": pd.DataFrame([p["qc"] for p in prods]).set_index("entry"),
        "b1_prereference": pd.DataFrame([p["b1"] for p in prods], index=idx),
        "b2_epi": pd.DataFrame([p["epi"] for p in prods], index=idx),
        "length_counts": pd.DataFrame([p["length"] for p in prods], index=idx,
                                      columns=[f"len_lt{lo}"] + [f"len_{i}" for i in range(lo, hi + 1)] + [f"len_gt{hi}"]),
        "motif4_counts": pd.DataFrame([p["motif"] for p in prods], index=idx,
                                      columns=motif_cols + ["invalid_fwd_nonACGT", "invalid_fwd_oob", "invalid_rev_nonACGT", "invalid_rev_oob"]),
        "mds_5mb": pd.DataFrame([p["mds_5mb"] for p in prods], index=idx, columns=coarse).assign(
            mds_global=[p["mds_global"] for p in prods]),
    }
    large = {"mds_500kb": pd.DataFrame(np.array([p["mds_500kb"] for p in prods], np.float32), index=idx, columns=fine_names())}
    for name, key, bins in (("delfi_bin_counts", "delfi_bins", ref.delfi_bins()), ("epi_bin_counts", "epi_bins", ref.epi_bins())):
        arr = np.stack([p[key] for p in prods])          # [sample, bin, 6]
        cols = ["short", "long", "short_cor", "long_cor", "all_raw", "dropped_gc"]
        large[name] = pd.DataFrame(arr.reshape(-1, len(cols)), columns=cols).assign(
            entry=np.repeat(entries, len(bins)), bin=np.tile(np.arange(len(bins)), len(entries)))
    for k, v in tables.items():
        v.to_parquet(out("features", f"{k}.parquet"))
    for k, v in large.items():
        v.to_parquet(out("features", "large", f"{k}.parquet"))
    return tables | large


def derive() -> pd.DataFrame:
    """Model-ready derived matrices (from features/*.parquet) and the column manifest. Reference-dependent arm
    z-scores use the fixed published ref54 panel; cohort/fold-specific panels belong to the modelling stage."""
    from .config import out
    f = lambda k: pd.read_parquet(out("features", f"{k}.parquet"))
    pre = f("b1_prereference")
    z = zscores(pre.filter(like="armmean_"), ref54_arm_stats())
    b1 = pd.concat([pre.filter(regex="^(cov|ratio)_"), z], axis=1)
    mot = f("motif4_counts").iloc[:, :256]
    ln = f("length_counts")
    derived = {"b1_ref54": b1, "motif4_freq": mot.div(mot.sum(1), axis=0),
               "length_freq_50_350": ln.filter(regex=r"^len_\d+$").pipe(lambda x: x.div(x.sum(1), axis=0))}
    for k, v in derived.items():
        v.to_parquet(out("features", f"{k}.parquet"))
    fam = {"b1_prereference": "B1 cov_/ratio_ (final, per-sample scaled) + pre-reference arm means",
           "b1_ref54": "B1 model-ready: cov_, ratio_, zscore_ vs published ref54 healthy panel",
           "b2_epi": "B2 chromatin-state (states_*) and histone (H3K*/H4K*) bin coverage, per-sample scaled",
           "length_counts": "integer fragment-length counts 50-350 bp + under/overflow",
           "length_freq_50_350": "length frequencies 50-350 bp", "motif4_counts": "4-mer end-motif counts + invalid totals",
           "motif4_freq": "4-mer end-motif frequencies", "mds_5mb": "regional MDS on 5 Mb grid + global MDS",
           "qc": "sample-level QC"}
    man = pd.concat([pd.DataFrame({"table": k, "column": f(k).columns, "description": d}) for k, d in fam.items()])
    man.to_csv(out("features", "columns.csv"), index=False)
    return man
