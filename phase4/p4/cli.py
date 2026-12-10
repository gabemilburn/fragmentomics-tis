"""Phase IV command line (run from phase4/):
  thin [--entries E ...]        download Cristiano runs, extract every thinning seed, delete the files
  extract-adal                  Phase II extraction (full depth) of each Adalsteinsson patient's primary ULP draw
  prepare RUN ...               feature matrices, specimens, partitions, QC -> outputs/<run>/data
  run RUN ... [--models M ...]  model tasks (CPU pool, then GPU models in this process) -> outputs/<run>/cache
  collect                       predictions, blends, metrics and comparison tables -> outputs/results
"""
import argparse
import json

from . import cohorts, data, thin
from .config import ROOT, cfg, out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("thin")
    t.add_argument("--entries", nargs="+")
    t.add_argument("--workers", type=int)
    e = sub.add_parser("extract-adal")
    e.add_argument("--workers", type=int)
    p = sub.add_parser("prepare")
    p.add_argument("runs", nargs="+", choices=list(cfg()["runs"]))
    r = sub.add_parser("run")
    r.add_argument("runs", nargs="+", choices=list(cfg()["runs"]))
    r.add_argument("--models", nargs="+")
    r.add_argument("--workers", type=int, default=cfg()["runtime"]["cpu_workers"])
    sub.add_parser("collect")
    a = ap.parse_args()
    match a.cmd:
        case "thin":
            thin.run(a.workers, a.entries)
        case "extract-adal":
            from p2 import pipeline
            runs = cohorts.adalsteinsson_runs()
            (ROOT / "metadata").mkdir(exist_ok=True)
            runs.to_csv(ROOT / "metadata/adalsteinsson_runs.csv", index=False)
            pipeline.run(runs[runs.primary], workers=a.workers or cfg()["runtime"]["extract_workers"],
                         log_path=out("logs", "adalsteinsson_extraction_log.jsonl"))
        case "prepare":
            for run in a.runs:
                print(json.dumps(data.prepare(run), indent=1, default=int))
        case "run":
            from . import evaluate
            evaluate.run_all(a.runs, a.models, a.workers)
        case "collect":
            from . import collect
            collect.collect()


if __name__ == "__main__":
    main()
