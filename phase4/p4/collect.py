"""Cached task records -> predictions (with blends), repeat-level metrics, summaries and the comparison tables.

Metrics follow Phase I: computed on each repeat's concatenated held-out predictions, then mean and SD over repeats.
Intervals are percentile bootstraps over patients (one specimen per patient in every run).
"""
import json

import joblib
import numpy as np
import pandas as pd
from p1 import metrics as p1metrics
from p1 import models as p1m
from p1.data import config as p1config
from p1.data import out as p1out
from p1.data import path as p1path
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

from . import data, features, teana
from .config import ROOT, cfg, out
from .evaluate import M, roster

SCORES = {"krr_auto"}   # class scores, not probabilities: rank metrics only
DEPTH = ["cristiano_full", "cristiano_s1", "cristiano_s2", "cristiano_s3"]


def rng() -> np.random.Generator:
    return np.random.default_rng(cfg()["bootstrap"]["seed"])


def boot_ci(x: np.ndarray) -> tuple[float, float]:
    """95% percentile interval of the mean of per-patient values x."""
    idx = rng().integers(0, len(x), (cfg()["bootstrap"]["n"], len(x)))
    return tuple(np.percentile(x[idx].mean(1), [2.5, 97.5]))


def records(run: str) -> list[dict]:
    return [joblib.load(p) for p in sorted(out(run, "cache").glob("*.pkl")) if not p.name.endswith(".failed.pkl")]


def predictions(run: str) -> pd.DataFrame:
    recs = records(run)
    p = pd.concat([r["pred"].assign(model=r["model"], repeat=r["repeat"], fold=r["fold"]) for r in recs], ignore_index=True)
    return pd.concat([p, blends(p, data.load(run).k)], ignore_index=True)


def blends(p: pd.DataFrame, k: int) -> pd.DataFrame:
    """Equal-weight probability averages, for partitions where every member has predictions."""
    pc = [f"p{c}" for c in range(k)]
    out_ = []
    for name, members in M["blends"].items():
        m = p[p.model.isin(members)].set_index(["repeat", "fold", "id", "model"])[["y", *pc]]
        n = m.groupby(level=["repeat", "fold", "id"]).size()
        avg = m.groupby(level=["repeat", "fold", "id"]).mean()[n == len(members)]
        if len(avg):
            out_.append(avg.reset_index().assign(model=name, y=lambda d: d.y.astype(int), pred=avg[pc].to_numpy().argmax(1)))
    return pd.concat(out_, ignore_index=True) if out_ else p.iloc[:0]


def scores(y: np.ndarray, pred: np.ndarray, P: np.ndarray, k: int, probabilities: bool) -> dict:
    s = p1metrics.scores(y, pred, P if np.isfinite(P).all() else None, k)
    if k == 2:
        s["top2"] = np.nan
        s["auroc"] = roc_auc_score(y, P[:, 1]) if np.isfinite(P).all() else np.nan
    ok = probabilities and np.isfinite(P).all()
    s["logloss"] = -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1))) if ok else np.nan
    cm = confusion_matrix(y, pred, labels=range(k))
    return s | {f"recall_{c}": r for c, r in enumerate(cm.diagonal() / cm.sum(1))}


def by_repeat(p: pd.DataFrame, k: int) -> pd.DataFrame:
    pc = [f"p{c}" for c in range(k)]
    rows = []
    for (model, r), g in p.groupby(["model", "repeat"], sort=False):
        assert g.id.is_unique
        rows.append({"model": model, "repeat": r, "n": len(g)} |
                    scores(g.y.to_numpy(), g.pred.to_numpy(), g[pc].to_numpy(), k, model not in SCORES))
    return pd.DataFrame(rows)


def order(models) -> list[str]:
    known = roster("adalsteinsson") + roster("bie") + list(M["blends"])
    return sorted(set(models), key=lambda m: known.index(m) if m in known else len(known))


def summarize(rep: pd.DataFrame) -> pd.DataFrame:
    metric = [c for c in rep.columns if c not in ("model", "repeat", "n")]
    s = rep.groupby("model")[metric].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.loc[order(s.index)].reset_index()


def correctness(p: pd.DataFrame) -> pd.DataFrame:
    """Per-patient fraction of repeats in which the top-1 prediction is correct: model x id."""
    return p.assign(c=p.y == p.pred).groupby(["model", "id"]).c.mean().unstack()


def paired(a: pd.Series, b: pd.Series) -> dict:
    """Mean per-patient difference b - a (patients of b) with its patient bootstrap interval."""
    d = (b - a.loc[b.index]).to_numpy()
    lo, hi = boot_ci(d)
    return {"diff": d.mean(), "diff_lo": lo, "diff_hi": hi}


def depth_table(preds: dict[str, pd.DataFrame], summ: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Full-depth vs thinned Cristiano: per-seed top-1, seed spread, and the paired (thinned mean - full) difference
    on the same held-out patients with a patient bootstrap interval."""
    cs = {r: correctness(preds[r]) for r in DEPTH}
    rows = []
    for model in order(set.intersection(*(set(c.index) for c in cs.values()))):
        full = cs["cristiano_full"].loc[model]
        thin = pd.concat([cs[r].loc[model] for r in DEPTH[1:]], axis=1).mean(1)
        top1 = {r: summ[r].set_index("model").loc[model] for r in DEPTH}
        rows.append({"model": model, "full_top1": top1["cristiano_full"].top1_mean,
                     "full_sd": top1["cristiano_full"].top1_std,
                     **{f"thin_{r[-2:]}_top1": top1[r].top1_mean for r in DEPTH[1:]},
                     "thin_mean_top1": np.mean([top1[r].top1_mean for r in DEPTH[1:]]),
                     "thin_seed_sd": np.std([top1[r].top1_mean for r in DEPTH[1:]], ddof=1),
                     **paired(full, thin),
                     "full_macro_f1": top1["cristiano_full"].macro_f1_mean,
                     "thin_mean_macro_f1": np.mean([top1[r].macro_f1_mean for r in DEPTH[1:]])})
    return pd.DataFrame(rows)


def released_b2(full: pd.DataFrame, k: int) -> pd.DataFrame:
    """Phase I on the ARTEMIS-released B2 matrix (same outer partitions), restricted to the reconstructed run's
    specimens and paired per patient against the reconstructed full-depth run."""
    files = [p1out("results", "predictions.csv.gz"), p1out("extension", "results", "predictions.csv.gz")]
    p = pd.concat([pd.read_csv(f, low_memory=False) for f in files])
    p = p[p.exp.isin(["B", "E1", "E2"]) & (p.fset == "B2") & p.pca.isna() & p.frac.isna()
          & p.id.isin(set(full.id)) & p.model.isin(set(full.model))]
    rel = summarize(by_repeat(p, k)).set_index("model")
    a, b = correctness(p), correctness(full)
    return pd.DataFrame([{"model": m, "released_top1": rel.at[m, "top1_mean"], "released_sd": rel.at[m, "top1_std"],
                          **paired(a.loc[m], b.loc[m])} for m in rel.index])


def feature_reliability() -> pd.DataFrame:
    """Per-feature Pearson correlation across specimens between full-depth and thinned values; quartiles by modality
    and seed (how much of each modality's between-specimen variation survives thinning)."""
    full = data.load("cristiano_full")
    z = lambda X: (X - X.mean(0)) / X.std(0)
    modality = features.manifest().set_index("column").modality.loc[list(full.columns)].to_numpy()
    rows = []
    for r in DEPTH[1:]:
        t = data.load(r)
        assert (t.specimens.id.to_numpy() == full.specimens.id.to_numpy()).all() and t.columns == full.columns
        rows.append(pd.DataFrame({"seed": r[-2:], "modality": modality, "r": (z(full.X) * z(t.X)).mean(0)}))
    q = pd.concat(rows).groupby(["modality", "seed"]).r.quantile([0.25, 0.5, 0.75]).unstack()
    return q.set_axis(["q25", "median", "q75"], axis=1).reset_index()


def single_split_ci(p: pd.DataFrame) -> pd.DataFrame:
    """Single-split runs (Bie): patient bootstrap interval for top-1 accuracy."""
    rows = []
    for model, g in p.groupby("model"):
        lo, hi = boot_ci((g.y == g.pred).to_numpy(float))
        rows.append({"model": model, "top1_lo": lo, "top1_hi": hi})
    return pd.DataFrame(rows)


def published_cristiano() -> pd.DataFrame:
    """Published ARTEMIS leave-one-out predictions restricted to the specimens in the Cristiano runs (context)."""
    classes = p1config()["classes"]
    ids = set(data.load("cristiano_full").specimens.id)
    s = pd.read_csv(p1path("published_scores"), index_col=0)
    s = s[s.id.isin(ids)]
    P = s[classes].to_numpy()
    y = pd.Categorical(s.Tumor_Type, categories=classes).codes
    rank = np.argsort(-P, 1, kind="stable")
    return (s.assign(top1=rank[:, 0] == y, top2=(rank[:, :2] == y[:, None]).any(1))
            .groupby("model").agg(n=("id", "size"), top1=("top1", "mean"), top2=("top2", "mean"))
            .loc[["ARTEMIS_DELFI_raw_Ensemble", "Mathios_DELFI"]].reset_index())


def detected_subset(full: pd.DataFrame, k: int) -> pd.DataFrame:
    """Context: top-1 / top-2 on this run's specimens that are in the paper's detected tissue-of-origin subset
    (Table 2, audit/artemis_too_detected_subset.csv), beside the paper's own predictions for the same specimens."""
    a = pd.read_csv(ROOT.parent / "audit/artemis_too_detected_subset.csv")
    a = a[a.in_published_subset & a.id.isin(set(full.id))]
    s = summarize(by_repeat(full[full.id.isin(a.id)], k))[["model", "top1_mean", "top1_std", "top2_mean"]]
    paper = {"model": "ARTEMIS (paper, Table 2)", "top1_mean": a.published_top1_correct.mean(),
             "top2_mean": a.published_top2_correct.mean()}
    return pd.concat([s, pd.DataFrame([paper])], ignore_index=True).assign(n=len(a))


def univariate_auc(run: str = "adalsteinsson") -> pd.DataFrame:
    """Adalsteinsson: how well depth or tumour fraction alone separate the classes (AUROC for Prostate, no fitting)."""
    s = data.load(run).specimens
    rows = []
    for col in ("log10_fragments", "tumor_fraction", "ulp_wgs_coverage"):
        x = s.dropna(subset=[col])
        y, v = x.y.to_numpy(), x[col].to_numpy()
        idx = rng().integers(0, len(x), (cfg()["bootstrap"]["n"], len(x)))
        b = [roc_auc_score(y[i], v[i]) for i in idx]
        rows.append({"variable": col, "n": len(x), "auroc_prostate": roc_auc_score(y, v),
                     "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5),
                     "median_breast": x[x.y == 0][col].median(), "median_prostate": x[x.y == 1][col].median()})
    return pd.DataFrame(rows)


def by_tumor_fraction(p: pd.DataFrame, run: str = "adalsteinsson") -> pd.DataFrame:
    """Adalsteinsson: AUROC and balanced accuracy within ichorCNA tumour-fraction strata (means over repeats)."""
    tf = data.load(run).specimens.set_index("id").tumor_fraction
    strata = pd.cut(tf, [0, 0.03, 0.10, 1.01], right=False, labels=["<3%", "3-10%", ">=10%"])
    p = p.assign(stratum=p.id.map(strata)).dropna(subset=["stratum"])
    rows = [{"model": m, "stratum": st, "n": len(g), "n_prostate": int(g.y.sum()),
             "auroc": roc_auc_score(g.y, g.p1) if g.p1.notna().all() else np.nan,
             "balanced_acc": balanced_accuracy_score(g.y, g.pred)}
            for (m, st, _), g in p.groupby(["model", "stratum", "repeat"], observed=True)]
    return pd.DataFrame(rows).groupby(["model", "stratum"], observed=True, sort=False).mean().reset_index()


def tasks_table(run: str) -> pd.DataFrame:
    keep = ["run", "model", "repeat", "fold", "status", "seed", "n_train", "n_test", "runtime_s", "cand_index",
            "calibrated", "pca_k", "context_blocks"]
    rows = []
    for r in records(run):
        rows.append({k: r.get(k) for k in keep} | {"params": json.dumps(r.get("params"), default=str),
                                                   "n_warnings": len(r.get("warnings", []))})
    return pd.DataFrame(rows)


def settings() -> dict:
    return {"conventional": {m: list(p1m.candidates(m)) for m in M["conventional"]},
            "pfn": M["pfn"], "blends": M["blends"], "teana_gbm": {"grid_size": len(teana.candidates()), **M["teana_gbm"]},
            "meta": M["meta"], "features": cfg()["features"], "thinning": cfg()["thinning"]}


def collect():
    res = lambda f: out("results", f)
    json.dump(settings(), open(res("model_settings.json"), "w"), indent=1, default=str)
    preds, summ = {}, {}
    runs = [r for r in cfg()["runs"] if out(r, "cache").exists() and any(out(r, "cache").glob("*.pkl"))]
    for run in runs:
        k = data.load(run).k
        p = preds[run] = predictions(run)
        p.to_csv(res(f"predictions_{run}.csv.gz"), index=False, float_format="%.6g")
        rep = by_repeat(p, k)
        rep.to_csv(res(f"metrics_by_repeat_{run}.csv"), index=False)
        summ[run] = summarize(rep)
        if data.load(run).splits.repeat.nunique() == 1:
            summ[run] = summ[run].merge(single_split_ci(p), on="model", how="left")
        summ[run].to_csv(res(f"summary_{run}.csv"), index=False)
        tasks_table(run).to_csv(res(f"tasks_{run}.csv"), index=False)
    if all(r in preds for r in DEPTH):
        depth_table(preds, summ).to_csv(res("depth_paired.csv"), index=False)
        feature_reliability().to_csv(res("feature_reliability.csv"), index=False)
    if "cristiano_full" in preds:
        published_cristiano().to_csv(res("published_cristiano.csv"), index=False)
        released_b2(preds["cristiano_full"], 7).to_csv(res("reconstructed_vs_released.csv"), index=False)
        detected_subset(preds["cristiano_full"], 7).to_csv(res("detected_subset_cristiano_full.csv"), index=False)
    if "adalsteinsson" in preds:
        univariate_auc().to_csv(res("adalsteinsson_univariate.csv"), index=False)
        by_tumor_fraction(preds["adalsteinsson"]).to_csv(res("adalsteinsson_by_tumor_fraction.csv"), index=False)
    from . import report
    report.write(runs)
