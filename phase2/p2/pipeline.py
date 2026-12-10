"""Bounded download -> extract -> delete pipeline over manifest entries; resumable from completed caches."""
import json
import multiprocessing as mp
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd

from . import extract
from .config import cfg, out, path

LOG = out("logs", "extraction_log.jsonl")


def done(entry: str) -> bool:
    m = path("cache") / entry / "meta.json"
    return m.exists() and json.load(open(m))["config_hash"] == extract.config_hash()


def download(row) -> tuple[Path, float]:
    dst = path("frag_dir") / f"{row.entry}.hg19.frag.tsv.bgz"
    t0 = time.time()
    if not (dst.exists() and dst.stat().st_size == row.bytes_hg19):
        tmp = dst.with_suffix(".part")
        subprocess.run(["curl", "-sSf", "--retry", "5", "--retry-delay", "10", "-o", str(tmp), row.url], check=True)
        if tmp.stat().st_size != row.bytes_hg19:
            raise IOError(f"{row.entry}: size {tmp.stat().st_size} != manifest {row.bytes_hg19}")
        tmp.rename(dst)
    return dst, time.time() - t0


def run_one(entry: str, frag: str, provenance: dict) -> dict:
    provenance["fragment_md5"] = extract.ref.md5(frag)
    return extract.extract(Path(frag), path("cache") / entry, entry, provenance)


def log(rec: dict, path: Path = LOG):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def run(entries: pd.DataFrame, workers: int | None = None, dl_workers: int | None = None, keep: bool | None = None,
        job=run_one, is_done=done, log_path: Path = LOG):
    """Apply `job(entry, fragment_path, provenance) -> {rows, runtime_s, peak_rss_mb}` to every manifest row not yet
    `is_done` (default: Phase II extraction into the cache). At most 2*workers fragment files sit on disk at once."""
    c = cfg()["extract"]
    workers, dl_workers = workers or c["workers"], dl_workers or c["download_workers"]
    keep = c["keep_fragments"] if keep is None else keep
    todo = [r for r in entries.itertuples() if not is_done(r.entry)]
    print(f"{len(entries) - len(todo)} cached, {len(todo)} to extract", flush=True)
    path("frag_dir").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(dl_workers) as dl, ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) as px:
        pending, it, n_ok = {}, iter(todo), 0
        def refill():
            while len(pending) < 2 * workers:
                r = next(it, None)
                if r is None:
                    return
                pending[dl.submit(download, r)] = ("dl", r)
        refill()
        while pending:
            fin, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                kind, r = pending.pop(f)
                try:
                    res = f.result()
                except Exception as e:
                    log({"entry": r.entry, "status": "failed", "stage": kind, "error": repr(e), "time": time.time()}, log_path)
                    print(f"FAILED {r.entry} {kind}: {e!r}", flush=True)
                    continue
                if kind == "dl":
                    frag, dl_s = res
                    prov = {"study": r.study, "url": r.url, "bytes": int(r.bytes_hg19), "download_s": round(dl_s, 1)}
                    pending[px.submit(job, r.entry, str(frag), prov)] = ("x", r)
                else:
                    n_ok += 1
                    log({"entry": r.entry, "status": "ok", "runtime_s": res["runtime_s"], "rows": res["rows"],
                         "peak_rss_mb": res["peak_rss_mb"], "time": time.time()}, log_path)
                    print(f"[{n_ok}/{len(todo)}] {r.entry} {res['rows']/1e6:.1f}M rows {res['runtime_s']}s", flush=True)
                    if not keep:
                        (path("frag_dir") / f"{r.entry}.hg19.frag.tsv.bgz").unlink(missing_ok=True)
            refill()
