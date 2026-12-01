"""Extension task lists (E1-E4) and the E4 shortlist, selected once from repeated-CV results before LOOCV."""
import json

import pandas as pd

from . import data
from .evaluate import Task

RF = [(r, f) for r in range(5) for f in range(5)]


def ext() -> dict:
    return data.config()["extension"]


def tasks(exp: str) -> list[Task]:
    cfg = ext()
    if exp in ("E1", "E2"):
        return [Task(exp, m, fs, r, f) for m in cfg[exp]["models"] for fs in cfg[exp]["feature_sets"] for r, f in RF]
    if exp == "E3":
        e = cfg["E3"]
        reps = [(m, "B1", p) for m in e["models"] for p in e["pca"]] + [("logreg_l2", "B3", p) for p in e["pca"]]
        reps += [(m, fs, p) for m in e["models"] for fs, n in e["controls"].items() for p in ("modality", n)]
        return [Task("E3", m, fs, r, f, pca=p) for m, fs, p in reps for r, f in RF]
    if exp == "E4":
        pm, audited = data.patient_map(), pd.read_csv(data.out("manifests", "patient_map.csv"))
        assert pm.patient.is_unique and pm[["id", "patient"]].equals(audited[["id", "patient"]]), "LOO assumes the audited singleton patients"
        n = len(pm)
        return [Task("E4", s["model"], s["fset"], 0, i, pca=s["pca"]) for s in shortlist()["entries"] for i in range(n)]
    raise KeyError(exp)


def shortlist_path():
    return data.out("extension", "manifests", "E4_shortlist.json")


def shortlist() -> dict:
    return json.load(open(shortlist_path()))


def select_shortlist() -> dict:
    """Fixed entries plus the best E1 SVM, best E2 kernel variant (per feature set) and one TabPFN PCA representation,
    each chosen by mean repeated-CV macro-F1 with top-1 as tie breaker."""
    s = pd.concat([pd.read_csv(data.out("results", "metrics_summary.csv")),
                   pd.read_csv(data.out("extension", "results", "metrics_summary.csv"))])
    s["pca"] = s.pca.astype(object).where(s.pca.notna(), None)
    best = lambda d: d.sort_values(["macro_f1_mean", "top1_mean"], ascending=False, kind="stable").iloc[0]
    pick = lambda r: {"model": r.model, "fset": r.fset, "pca": None if r.pca is None else (r.pca if r.pca == "modality" else int(float(r.pca))),
                      "source_exp": r.exp, "cv_macro_f1": round(r.macro_f1_mean, 4), "cv_top1": round(r.top1_mean, 4)}
    fixed = [("logreg_l2", "B1"), ("logreg_l2", "B3"), ("logreg_enet", "B3"), ("tabpfn", "B1"), ("tabpfn", "B3"), ("mlp", "B3")]
    unreduced = s[s.exp.isin(["A", "B"])]
    entries = [pick(unreduced[(unreduced.model == m) & (unreduced.fset == fs)].iloc[0]) for m, fs in fixed]
    for exp in ("E1", "E2"):
        for fs in ("B1", "B3"):
            entries.append(pick(best(s[(s.exp == exp) & (s.fset == fs)])))
    entries.append(pick(best(s[(s.model == "tabpfn") & s.exp.isin(["C1", "E3"])])))
    sel = {"rule": "mean repeated-CV macro-F1, top-1 tie breaker; SVM and kernel variants chosen per feature set (B1, B3)",
           "entries": entries}
    json.dump(sel, open(shortlist_path(), "w"), indent=1)
    return sel
