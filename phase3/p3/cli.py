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
LOO_CSV = data.OUT / "loo_results.csv"
PRED_STORE = data.STORE / "dev_pred"  # per-checkpoint development predictions (for post-hoc ensembles), outside git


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
                PRED_STORE.mkdir(parents=True, exist_ok=True)
                pred.to_csv(PRED_STORE / f"{run}_{path.stem}_{rep.replace(':', '-')}.csv.gz", index=False)
                s = ev.summary_dev(pred)
                rows.append(dict(run=run, tasks=int(path.stem.split("_")[1]), rep=rep, n_perm=a.n_perm, **s,
                                 seconds=time.time() - t))
                print(json.dumps(rows[-1]), flush=True)
    append(DEV_CSV, rows)


def cmd_full(a):
    """Full protocol (25 saved outer folds), development protocol (--dev) or leave-one-out (--loo)."""
    for name in a.names:
        predictor, meta = ENSEMBLES[name]()
        t = time.time()
        mode = "dev" if a.dev else "loo" if a.loo else "full"
        splits = {"dev": ev.dev_splits, "loo": ev.loo_splits, "full": ev.full_splits}[mode]()
        pred = ev.predict(predictor, splits)
        out = data.OUT / f"{mode}_pred"
        out.mkdir(parents=True, exist_ok=True)
        pred.to_csv(out / f"{name}.csv.gz", index=False)
        if mode == "dev":
            row = dict(run=name, **meta, **ev.summary_dev(pred), seconds=time.time() - t)
            append(DEV_CSV, [row])
        else:
            s = ev.summary_full(pred if mode == "loo" else pred[pred.stage == "outer"])
            row = dict(name=name, **meta, **{f"{k}_{st}": v for st, r in s.iterrows() for k, v in r.items()},
                       seconds=time.time() - t)
            append(LOO_CSV if mode == "loo" else FULL_CSV, [row])
        print(json.dumps(row), flush=True)


def cmd_blend(a):
    """Equal-weight blend of stored development predictions (files in PRED_STORE or outputs/dev_pred)."""
    find = lambda n: next(p for p in (PRED_STORE / f"{n}.csv.gz", data.OUT / "dev_pred" / f"{n}.csv.gz") if p.exists())  # noqa: E731
    pred = ev.blend([pd.read_csv(find(n)) for n in a.members])
    row = dict(run=a.name, kind="blend:" + "+".join(a.members), **ev.summary_dev(pred))
    if a.save:
        append(DEV_CSV, [row])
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
    p.add_argument("--loo", action="store_true", help="leave-one-out instead of the 25 outer folds")
    p = sub.add_parser("blend")
    p.add_argument("name")
    p.add_argument("members", nargs="+", help="stored dev prediction names, e.g. s_latent_ckpt_0080000_pca100 lr_ref")
    p.add_argument("--save", action="store_true", help="append the result to dev_results.csv")
    a = ap.parse_args()
    if a.cmd == "train":
        for r in a.runs:
            rec = train(RUNS[r])
            print(json.dumps({k: rec[k] for k in ("params", "train_seconds", "peak_gpu_gb", "tasks_seen")}), flush=True)
    elif a.cmd == "dev":
        cmd_dev(a)
    elif a.cmd == "full":
        cmd_full(a)
    elif a.cmd == "blend":
        cmd_blend(a)


if __name__ == "__main__":
    main()
