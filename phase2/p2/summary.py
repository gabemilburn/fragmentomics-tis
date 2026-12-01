"""QC and resource summaries for the reports (from cache metadata, extraction log and assembled QC)."""
import json

import pandas as pd

from .config import out, path


def qc_by_study() -> pd.DataFrame:
    qc = pd.read_parquet(out("features", "qc.parquet"))
    rows = pd.read_csv(out("features", "rows.csv"), index_col="entry")
    q = qc.join(rows[["study", "group"]])
    q["retained_frac"] = q.retained / q.rows
    agg = {"runs": ("rows", "size"), "rows_M_median": ("rows", lambda x: x.median() / 1e6),
           "retained_frac_median": ("retained_frac", "median"), "mapq30_frac_median": ("frac_mapq_ge30_canonical", "median"),
           "median_width": ("median_width", "median"), "frac_lt100_median": ("frac_lt100", "median"),
           "short_long_ratio_median": ("short_long_ratio", "median"), "mean_frag_gc_median": ("mean_frag_gc", "median"),
           "depth_x_median": ("depth_proxy_x", "median"), "depth_x_min": ("depth_proxy_x", "min"),
           "dropped_gc_frac_median": ("frac_dropped_gc_target", "median"),
           "zero_delfi_bins_max": ("zero_delfi_kept_bins", "max"), "zero_epi_bins_max": ("zero_epi_kept_bins", "max")}
    return q.groupby("study").agg(**agg).round(4)


def resources() -> dict:
    log = pd.read_json(out("logs", "extraction_log.jsonl"), lines=True)
    ok = log[log.status == "ok"].drop_duplicates("entry", keep="last")
    metas = [json.load(open(path("cache") / e / "meta.json")) for e in ok.entry]
    m = pd.DataFrame(metas)
    cache_bytes = sum((path("cache") / e / "stats.npz").stat().st_size for e in ok.entry)
    span_h = (ok.time.max() - log.time.min()) / 3600
    return {"samples_ok": len(ok), "failures": int((log.status == "failed").sum()),
            "failed_entries": sorted(set(log.entry[log.status == "failed"]) - set(ok.entry)),
            "downloaded_GB": round(m.bytes.sum() / 1e9, 1), "fragments_B": round(m.rows.sum() / 1e9, 2),
            "extract_s_per_Mfrag_median": round((m.runtime_s / (m.rows / 1e6)).median(), 3),
            "extract_runtime_s_median": m.runtime_s.median(), "extract_runtime_s_max": m.runtime_s.max(),
            "peak_rss_mb_max_incl_shared_genome_mmap": m.peak_rss_mb.max(),
            "download_s_median": m.download_s.median() if "download_s" in m else None,
            "cache_GB": round(cache_bytes / 1e9, 2), "cache_MB_per_sample": round(cache_bytes / len(ok) / 1e6, 2),
            "wall_hours_first_log_to_last_ok": round(span_h, 2)}
