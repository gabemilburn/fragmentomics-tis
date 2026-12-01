"""Gather cached task records into result CSVs and compute repeat-level metrics."""
import json

import joblib
import numpy as np
import pandas as pd

from . import data, metrics

KEYS = ["exp", "model", "fset", "pca", "frac"]


def records(prefix=()):
    root = data.out(*prefix, "cache")
    ok = [joblib.load(p) for p in sorted(root.rglob("*.pkl")) if not p.name.endswith(".failed.pkl")]
    failed = [joblib.load(p) for p in sorted(root.rglob("*.failed.pkl"))]
    return ok, failed


def task_row(r: dict) -> dict:
    inner = r.get("inner_scores")
    return {k: r.get(k) for k in KEYS + ["repeat", "fold", "status", "n_train_patients", "n_train_specimens", "cand_index",
                                         "tune_s", "fit_s", "predict_s", "calibrated", "tabpfn_n_estimators", "seed"]} | {
        "explained_variance": json.dumps(r.get("explained_variance")),
        "params": json.dumps(r.get("params")),
        "inner_mean_macro_f1": json.dumps(None if inner is None else np.round(np.mean(inner, axis=1), 4).tolist()),
        "inner_fold_macro_f1": json.dumps(inner),
        "n_warnings": len(r.get("warnings", [])),
        "retries": sum("retry:" in w for w in r.get("warnings", [])),
        "warnings": " | ".join(sorted(set(r.get("warnings", []))))[:2000],
    }


def published_reference() -> pd.DataFrame:
    cfg = data.config()
    s = pd.read_csv(data.path("published_scores"), index_col=0)
    classes = cfg["classes"]
    s["argmax"] = np.array(classes)[s[classes].to_numpy().argmax(1)]
    rank = (-s[classes].to_numpy()).argsort(1, kind="stable")[:, :2]
    s["top2"] = [t in np.array(classes)[r] for t, r in zip(s.Tumor_Type, rank)]
    return (s.assign(top1=s.argmax == s.Tumor_Type).groupby("model").agg(n=("id", "size"), top1=("top1", "mean"), top2=("top2", "mean"))
            .reset_index())


def collect(prefix=()):
    """prefix=() for Phase I (outputs/), ('extension',) for the extension (outputs/extension/)."""
    out = lambda f: data.out(*prefix, "results", f)
    ok, failed = records(prefix)
    k = len(data.config()["classes"])
    tasks = pd.DataFrame([task_row(r) for r in ok + failed])
    tasks.to_csv(out("tasks.csv"), index=False)
    preds = pd.concat([r["pred"].assign(**{c: r[c] for c in KEYS + ["repeat", "fold"]}) for r in ok if "pred" in r], ignore_index=True)
    preds["pca"] = preds.pca.astype("Int64") if not prefix else preds.pca.astype("string")
    cols = KEYS + ["repeat", "fold", "id", "y", "pred"] + [f"p{i}" for i in range(k)]
    preds[cols].to_csv(out("predictions.csv.gz"), index=False, float_format="%.6g")

    complete = preds.groupby(KEYS + ["repeat"], dropna=False).id.transform("size") == preds.id.nunique()
    rep = metrics.per_repeat(preds[complete], KEYS, k)
    rep.to_csv(out("metrics_by_repeat.csv"), index=False)
    cv = preds[preds.exp != "E4"]  # LOO folds are singletons
    metrics.per_repeat(cv, KEYS + ["fold"], k).to_csv(out("metrics_by_fold.csv"), index=False)
    metrics.summarize(rep, KEYS).to_csv(out("metrics_summary.csv"), index=False)
    if not prefix:
        published_reference().to_csv(out("published_reference.csv"), index=False)
    print(tasks.groupby(["exp", "model"]).status.value_counts().to_string())
