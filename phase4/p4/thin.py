"""Uniform thinning before feature extraction. For each seed, exactly `target` rows of a FinaleDB fragment file
(every row when the file has fewer) are drawn uniformly without replacement and streamed through the Phase II
extractor; one pass over the file serves every seed. The file must be byte-identical to the one Phase II extracted
(md5), whose row count fixes the sampling frame."""
import json
import time
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow as pa
from p2 import assemble as A
from p2 import extract as X
from p2 import pipeline
from p2.reference import md5

from . import cohorts
from .config import cfg, out, path

VERSION = "1"


@cache
def target() -> int:
    m = cohorts.finaledb()
    return int(m[m.study == cfg()["thinning"]["target_study"]].frags_hg19.median())


def seeds() -> list[int]:
    return cfg()["thinning"]["seeds"]


def seed_dir(seed: int) -> Path:
    return path("thin_cache") / f"s{seed}"


def rows_to_keep(n: int, m: int, seed: int, entry: str) -> np.ndarray:
    """Sorted indices of m of n rows drawn without replacement, reproducible per (seed, entry)."""
    if n <= m:
        return np.arange(n)
    rng = np.random.default_rng([seed, int(entry.removeprefix("EE"))])
    return np.sort(rng.choice(n, size=m, replace=False))


def in_batch(idx: np.ndarray, offset: int, length: int) -> np.ndarray:
    """Positions within the batch [offset, offset + length) of the sorted global indices idx."""
    lo, hi = np.searchsorted(idx, [offset, offset + length])
    return idx[lo:hi] - offset


def is_done(entry: str) -> bool:
    def ok(p: Path) -> bool:
        if not p.exists():
            return False
        m = json.load(open(p))
        return (m["config_hash"], m["target"], m["thin_version"]) == (X.config_hash(), target(), VERSION)
    return all(ok(seed_dir(s) / entry / "meta.json") for s in seeds())


def extract(entry: str, frag: str, provenance: dict) -> dict:
    """pipeline job: thinned extraction of one downloaded fragment file for every seed."""
    t0 = time.time()
    full = A.meta(entry)
    if md5(frag) != full["fragment_md5"]:
        raise ValueError(f"{entry}: fragment file differs from the one Phase II extracted")
    n, m = full["rows"], target()
    keep = {s: rows_to_keep(n, m, s, entry) for s in seeds()}
    acc = {s: X.Accumulator() for s in seeds()}
    offset = 0
    for batch in X.read_batches(Path(frag)):
        for s, idx in keep.items():
            pos = in_batch(idx, offset, batch.num_rows)
            if len(pos):
                acc[s].chunk(batch.take(pa.array(pos)))
        offset += batch.num_rows
    if offset != n:
        raise ValueError(f"{entry}: {offset} rows streamed, Phase II recorded {n}")
    for s in seeds():
        prov = provenance | {"seed": s, "target": m, "rows_full": n, "thin_version": VERSION}
        meta = X.write(acc[s], len(keep[s]), seed_dir(s) / entry, entry, t0, prov)
    return {"rows": n, "runtime_s": round(time.time() - t0, 1), "peak_rss_mb": meta["peak_rss_mb"]}


def run(workers: int | None = None, entries: list[str] | None = None):
    """Download -> thin -> delete for the Cristiano tissue-of-origin specimens' runs (or the given entries)."""
    m = cohorts.finaledb().set_index("entry").loc[entries or cohorts.cristiano().entry].reset_index()
    pipeline.run(m, workers=workers or cfg()["runtime"]["extract_workers"], job=extract, is_done=is_done,
                 log_path=out("logs", "thin_log.jsonl"))
