"""Command line: prepare | run <EXP> | collect | report."""
import argparse
import json
import os
import platform
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import data, extension, models, splits
from .evaluate import Task, run_cached

LEARNED = [m for m in data.config()["models"] if m != "majority"]
ALL = list(data.config()["models"])


def prepare():
    cfg = data.config()
    audit = data.audit()
    X, y, pm = data.load("B3")
    groups, ids = pm.patient.to_numpy(), pm.id.to_numpy()
    data.feature_manifest().to_csv(data.out("manifests", "feature_manifest.csv"), index=False)
    pm.to_csv(data.out("manifests", "patient_map.csv"), index=False)
    man = splits.outer_manifest(y, groups, ids)
    audit["split_checks"] = splits.verify(man, len(cfg["classes"]))
    man.to_csv(data.out("manifests", "outer_splits.csv"), index=False)
    lc = []
    for r, f, tr, _ in splits.outer_splits(man):
        for frac, idx in splits.lc_subsets(y, groups, tr, splits.inner_seed(r, f)).items():
            lc.append(pd.DataFrame({"repeat": r, "fold": f, "fraction": frac, "id": ids[idx], "patient": groups[idx], "y": y[idx]}))
    lc = pd.concat(lc)
    lc.to_csv(data.out("manifests", "learning_curve_subsets.csv"), index=False)
    counts = lc.groupby(["fraction", "repeat", "fold"]).agg(patients=("patient", "nunique"), specimens=("id", "size"))
    audit["learning_curve_counts"] = {str(fr): {"patients": [int(g.patients.min()), int(g.patients.max())],
                                                "specimens": [int(g.specimens.min()), int(g.specimens.max())]}
                                      for fr, g in counts.groupby("fraction")}
    json.dump({m: list(models.candidates(m)) for m in ALL}, open(data.out("manifests", "candidates.json"), "w"), indent=1)
    json.dump(audit, open(data.out("manifests", "audit.json"), "w"), indent=1, default=str)
    print(json.dumps(audit, indent=1, default=str))


def tasks(exp: str, model_names: list[str]) -> list[Task]:
    cfg = data.config()["experiments"]
    rf = [(r, f) for r in range(len(data.config()["cv"]["repeats"])) for f in range(data.config()["cv"]["outer_folds"])]
    match exp:
        case "A":
            return [Task("A", m, "B3", r, f) for m in model_names for r, f in rf]
        case "B":
            return [Task("B", m, fs, r, f) for m in model_names if m != "majority" for fs in cfg["B"]["feature_sets"] for r, f in rf]
        case "C1":
            return [Task("C1", m, "B3", r, f, pca=p) for m in model_names if m != "majority" for p in cfg["C1"]["pca"] for r, f in rf]
        case "C2":
            return [Task("C2", m, "B3", r, f, frac=fr) for m in model_names for fr in cfg["C2"]["fractions"] for r, f in rf]
    raise KeyError(exp)


def run(exps: list[str], model_names: list[str], workers: int, limit: int | None):
    ts = [t for e in exps for t in (extension.tasks(e) if e.startswith("E") else tasks(e, model_names))
          if not t.path.exists() and t.model in model_names][:limit]
    cpu = [t for t in ts if t.model not in models.GPU]
    gpu = [t for t in ts if t.model in models.GPU]
    t0 = time.time()
    # Heavy models first so the pool drains evenly.
    cost = {"catboost": 0, "xgboost": 1, "random_forest": 2, "mlp": 3, "logreg_enet": 4, "klr_auto": 5, "klr_rbf": 6, "klr_laplacian": 6}
    cpu.sort(key=lambda t: cost.get(t.model, 9))
    status = Parallel(n_jobs=workers, verbose=5)(delayed(run_cached)(t, 1) for t in cpu)
    status += [run_cached(t) for t in gpu]
    tally = pd.Series(status).value_counts().to_dict()
    print(f"{exps}: {len(ts)} tasks in {time.time() - t0:.0f}s -> {tally}")


def environment() -> dict:
    import torch
    pkgs = ["numpy", "pandas", "scikit-learn", "xgboost", "catboost", "tabpfn", "torch", "matplotlib"]
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "packages": {p: version(p) for p in pkgs}}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("exp", nargs="+", choices=["A", "B", "C1", "C2", "E1", "E2", "E3", "E4"])
    r.add_argument("--models", nargs="+", default=ALL + list(data.config()["extension"]["models"]))
    r.add_argument("--workers", type=int, default=data.config()["runtime"]["cpu_workers"])
    r.add_argument("--limit", type=int)
    sub.add_parser("collect")
    sub.add_parser("report")
    for c in ("ext-collect", "ext-select", "ext-analyze", "ext-report"):
        sub.add_parser(c)
    a = ap.parse_args()
    match a.cmd:
        case "prepare":
            prepare()
        case "run":
            run(a.exp, a.models, a.workers, a.limit)
        case "collect":
            from .collect import collect
            json.dump(environment(), open(data.out("results", "environment.json"), "w"), indent=1)
            collect()
        case "report":
            from .report import report
            report()
        case "ext-collect":
            from .collect import collect
            json.dump(environment(), open(data.out("extension", "results", "environment.json"), "w"), indent=1)
            collect(("extension",))
        case "ext-select":
            print(json.dumps(extension.select_shortlist(), indent=1))
        case "ext-analyze":
            from .analysis import analyze
            analyze()
        case "ext-report":
            from .report_ext import report
            report()


if __name__ == "__main__":
    main()
