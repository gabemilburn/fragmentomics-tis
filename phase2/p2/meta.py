"""FinaleDB metadata: fetch all sequencing runs, flatten, and probe fragment-file sizes."""
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from .config import cfg, out

RAW = out("metadata", "finaledb_seqruns.jsonl")
RUNS = out("metadata", "finaledb_runs.csv")


def fetch(page: int = 200) -> list[dict]:
    api, rows = cfg()["finaledb"]["api"], []
    while True:
        r = requests.get(f"{api}/seqrun", params={"limit": page, "offset": len(rows)}, timeout=120).json()
        rows += r["results"]
        if not r["results"] or len(rows) >= r["total"]:
            return rows


def frag_key(run: dict, assembly: str) -> str | None:
    return next((a["key"] for a in run["analysis"].get(assembly, []) if a["desc"] == "fragment"), None)


def flatten(runs: list[dict]) -> pd.DataFrame:
    def row(r):
        s, p, q = r.get("sample") or {}, r["publication"], r.get("seqConfig") or {}
        return {"entry": f"EE{r['id']}", "run_alt_id": (r.get("altId") or {}).get("original"), "assay": r["assay"],
                "pub_id": p["id"], "pub": p["citeShort"], "pmid": p["identifiers"].get("pmid"),
                "doi": p["identifiers"].get("doi"), "sample_id": s.get("id"), "sample_name": s.get("name"),
                "tissue": s.get("tissue"), "disease": s.get("disease"), "age": s.get("age"), "gender": s.get("gender"),
                "instrument": q.get("instrument"), "readlen": q.get("readlen"), "layout": q.get("seq_layout"),
                "frags_hg19": (r.get("fragNum") or {}).get("hg19"), "frags_hg38": (r.get("fragNum") or {}).get("hg38"),
                "key_hg19": frag_key(r, "hg19"), "key_hg38": frag_key(r, "hg38")}
    return pd.DataFrame(map(row, runs))


def content_length(key: str | None) -> float:
    if key is None:
        return float("nan")
    h = requests.head(f"{cfg()['finaledb']['files']}/{key}", timeout=60)
    return float(h.headers.get("Content-Length", "nan")) if h.ok else float("nan")


def build() -> pd.DataFrame:
    runs = fetch()
    RAW.write_text("".join(json.dumps(r) + "\n" for r in runs))
    df = flatten(runs)
    with ThreadPoolExecutor(16) as ex:
        df["bytes_hg19"] = list(ex.map(content_length, df.key_hg19))
    df.to_csv(RUNS, index=False)
    return df


def runs() -> pd.DataFrame:
    return pd.read_csv(RUNS)
