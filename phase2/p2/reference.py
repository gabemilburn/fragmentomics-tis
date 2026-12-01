"""Pinned reference assets: hg19 sequence arrays, DELFI 5 Mb bins, ARTEMIS epigenetic bins, GC targets, arm reference panel.

Genome arrays (per chromosome, in ref_dir/genome):
  <chr>.code.npy   uint8 base codes A=0 C=1 G=2 T=3 other=4
  <chr>.gccum.npy  int32 cumulative C/G count, length L+1 (GC of 0-based [s,e) = cum[e]-cum[s])
"""
import gzip
import hashlib
import json
from functools import cache

import numpy as np
import pandas as pd

from .config import cfg, out, path

CHROMS = cfg()["filters"]["chroms"]
CHR_IDX = {c: i for i, c in enumerate(CHROMS)}
LUT = np.full(256, 4, np.uint8)
for i, b in enumerate(b"ACGT"):
    LUT[b] = LUT[b + 32] = i


def genome_dir():
    d = path("ref_dir") / "genome"
    d.mkdir(parents=True, exist_ok=True)
    return d


def md5(p, block=1 << 24) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def _fasta_records(fa):
    name, seq = None, []
    with gzip.open(fa, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                if name:
                    yield name, b"".join(seq)
                name, seq = line[1:].strip().decode(), []
            elif name in CHR_IDX:
                seq.append(line.rstrip())
    yield name, b"".join(seq)


def build_genome() -> dict:
    fa = path("ref_dir") / "hg19.fa.gz"
    sizes = {}
    for name, seq in _fasta_records(fa):
        if name not in CHR_IDX:
            continue
        code = LUT[np.frombuffer(seq, np.uint8)]
        cum = np.zeros(len(code) + 1, np.int32)
        np.cumsum((code == 1) | (code == 2), out=cum[1:])
        np.save(genome_dir() / f"{name}.code.npy", code)
        np.save(genome_dir() / f"{name}.gccum.npy", cum)
        sizes[name] = len(code)
    ucsc = dict(l.split() for l in open(path("ref_dir") / "hg19.chrom.sizes"))
    assert all(int(ucsc[c]) == n for c, n in sizes.items()) and len(sizes) == len(CHROMS)
    expected = dict(l.split()[::-1] for l in open(path("ref_dir") / "md5sum.txt"))
    manifest = {"fasta": "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz",
                "fasta_md5": md5(fa), "fasta_md5_expected": expected.get("hg19.fa.gz"), "chrom_sizes": sizes}
    json.dump(manifest, open(out("config", "genome_manifest.json"), "w"), indent=1)
    return manifest


@cache
def genome(chrom: str) -> tuple[np.ndarray, np.ndarray]:
    d = genome_dir()
    return np.load(d / f"{chrom}.code.npy", mmap_mode="r"), np.load(d / f"{chrom}.gccum.npy", mmap_mode="r")


@cache
def chrom_sizes() -> np.ndarray:
    return np.array([json.load(open(out("config", "genome_manifest.json")))["chrom_sizes"][c] for c in CHROMS], np.int64)


def chrom_offsets() -> np.ndarray:
    """Global coordinate offset of each chromosome (concatenated genome)."""
    return np.concatenate([[0], np.cumsum(chrom_sizes())[:-1]])


# --- bins -------------------------------------------------------------------------------------------

def _keep(b: pd.DataFrame) -> pd.Series:
    """Upstream bin mask (x1_bin_corrected.r / 03-bin_corrected.r): map >= 0.90 & gc >= 0.30."""
    return (b["map"] >= 0.90) & (b["gc"] >= 0.30)


def _sorted(b: pd.DataFrame) -> pd.DataFrame:
    b = b.assign(cidx=b.chr.map(CHR_IDX)).sort_values(["cidx", "start", "end"]).reset_index(drop=True)
    return b


@cache
def delfi_bins() -> pd.DataFrame:
    """All 532 Mathios 5 Mb bins (1-based closed). `feature` = upstream cov_/ratio_ index for the 473 autosomal kept bins."""
    b = _sorted(pd.read_csv(path("lucas_wflow") / "code/preprocessing/bins_5mb.csv"))
    b["keep"] = _keep(b)
    b["feature"] = pd.NA
    auto = b.keep & (b.chr != "chrX")
    b.loc[auto, "feature"] = np.arange(1, auto.sum() + 1)
    return b


@cache
def epi_bins() -> pd.DataFrame:
    """All 559 ARTEMIS epigenetic 1 Mb bins; `feature` = published column name for the 551 kept bins."""
    b = _sorted(pd.read_csv(path("artemis") / "data/Epi_Reference_Bins.csv", index_col=0))
    b["keep"] = _keep(b)
    b["feature"] = pd.NA
    k = b.keep
    b.loc[k, "feature"] = b.ref[k] + "_" + pd.Series(np.arange(1, k.sum() + 1), index=b.index[k]).astype(str)
    b["family"] = np.where(b.ref.str.startswith("states_"), "states", "histone")
    return b


def motif_bins() -> tuple[np.ndarray, int]:
    """Offsets of the regional end-motif grid per chromosome and total number of fine bins."""
    n = -(-chrom_sizes() // cfg()["motif_bin"])
    return np.concatenate([[0], np.cumsum(n)]), int(n.sum())


@cache
def gc_target(name: str = "target55") -> np.ndarray:
    """Reference GC target (median healthy fragment count per chr x GC%), shape [chrom, 101], NaN where absent."""
    t = pd.read_csv(path("plasmatools_hiseq") / f"data-derived/{name}.csv")
    a = np.full((len(CHROMS), cfg()["gc_strata"]), np.nan)
    t = t[t.seqnames.isin(CHR_IDX)]
    a[t.seqnames.map(CHR_IDX), np.rint(t.gc * 100).astype(int)] = t.gcmed
    return a


@cache
def ref54_bins() -> pd.DataFrame:
    """Healthy LUCAS panel bin counts used by upstream 04-getZscores.r (refbins54.csv)."""
    return pd.read_csv(path("plasmatools_hiseq") / "data-derived/refbins54.csv")


def write_manifest():
    files = {"bins_5mb": path("lucas_wflow") / "code/preprocessing/bins_5mb.csv",
             "epi_bins": path("artemis") / "data/Epi_Reference_Bins.csv",
             "target55": path("plasmatools_hiseq") / "data-derived/target55.csv",
             "refbins54": path("plasmatools_hiseq") / "data-derived/refbins54.csv"}
    m = {k: {"path": str(v), "md5": md5(v)} for k, v in files.items()}
    m["n_delfi_bins"], m["n_delfi_features"] = len(delfi_bins()), int(delfi_bins().feature.notna().sum())
    m["n_epi_bins"], m["n_epi_features"] = len(epi_bins()), int(epi_bins().feature.notna().sum())
    m["n_motif_bins"] = motif_bins()[1]
    json.dump(m, open(out("config", "asset_manifest.json"), "w"), indent=1)
    delfi_bins().to_csv(out("config", "delfi_bins.csv"), index=False)
    epi_bins().to_csv(out("config", "epi_bins.csv"), index=False)
    return m
