"""python -m p3.cli train <run>... | dev <run> [--reps ...] [--ckpts last|all] | full <name> | leaderboard"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import data, evaluate as ev
from .runs import ENSEMBLES, RUNS
from .train import train

DEV_CSV = data.OUT / "dev_results.csv"
FULL_CSV = data.OUT / "full_results.csv"


def ckpts(run: str, which: str) -> list[Path]:
    paths = sorted((data.STORE / "runs" / run).glob("ckpt_*.pt"))
    return paths if which == "all" else paths[-1:]


def append(csv: Path, rows: list[dict]):
    """Append rows, widening the file's columns when a new kind of row brings new fields."""
    df = pd.DataFrame(rows)
    if csv.exists():
        df = pd.concat([pd.read_csv(csv), df], ignore_index=True)
    df.to_csv(csv, index=False)


def cmd_dev(a):
    rows = []
    for run in a.runs:
        for path in ckpts(run, a.ckpts):
            for rep in a.reps:
                t = time.time()
                pred = ev.predict(ev.PFNPredictor(path, rep, a.n_perm), ev.dev_splits())
                s = ev.summary_dev(pred)
                rows.append(dict(run=run, tasks=int(path.stem.split("_")[1]), rep=rep, n_perm=a.n_perm, **s,
                                 seconds=time.time() - t))
                print(json.dumps(rows[-1]), flush=True)
    append(DEV_CSV, rows)


def cmd_full(a):
    for name in a.names:
        predictor, meta = ENSEMBLES[name]()
        t = time.time()
        splits = ev.full_splits() if not a.dev else ev.dev_splits()
        pred = ev.predict(predictor, splits)
        out = data.OUT / ("dev_pred" if a.dev else "full_pred")
        out.mkdir(parents=True, exist_ok=True)
        pred.to_csv(out / f"{name}.csv.gz", index=False)
        if a.dev:
            row = dict(run=name, **meta, **ev.summary_dev(pred), seconds=time.time() - t)
            append(DEV_CSV, [row])
        else:
            s = ev.summary_full(pred[pred.stage == "outer"])
            row = dict(name=name, **meta, **{f"{k}_{st}": v for st, r in s.iterrows() for k, v in r.items()},
                       seconds=time.time() - t)
            append(FULL_CSV, [row])
        print(json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("runs", nargs="+")
    p = sub.add_parser("dev")
    p.add_argument("runs", nargs="+")
    p.add_argument("--reps", nargs="+", default=["pca50"])
    p.add_argument("--ckpts", default="last")
    p.add_argument("--n_perm", type=int, default=16)
    p = sub.add_parser("full")
    p.add_argument("names", nargs="+")
    p.add_argument("--dev", action="store_true", help="development protocol instead of the 25 outer folds")
    a = ap.parse_args()
    if a.cmd == "train":
        for r in a.runs:
            rec = train(RUNS[r])
            print(json.dumps({k: rec[k] for k in ("params", "train_seconds", "peak_gpu_gb", "tasks_seen")}), flush=True)
    elif a.cmd == "dev":
        cmd_dev(a)
    elif a.cmd == "full":
        cmd_full(a)


if __name__ == "__main__":
    main()
