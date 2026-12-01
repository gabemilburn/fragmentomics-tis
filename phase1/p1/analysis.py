"""Extension analyses on saved predictions: comparisons (E1-E4), disagreement and fixed ensembles (E5), diagnostics (E6)."""
import json

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import data, evaluate, metrics, models, splits
from .evaluate import Task

K = 7
P = [f"p{i}" for i in range(K)]
KEYS = ["exp", "model", "fset", "pca"]
M = metrics.PRIMARY + metrics.SECONDARY
L2_B1, TAB_B1 = ("B", "logreg_l2", "B1", ""), ("B", "tabpfn", "B1", "")
L2_B3, TAB_B3 = ("A", "logreg_l2", "B3", ""), ("A", "tabpfn", "B3", "")
ENSEMBLES = {"L2 B1 + TabPFN B1": (L2_B1, TAB_B1), "L2 B3 + TabPFN B3": (L2_B3, TAB_B3), "L2 B3 + TabPFN B1": (L2_B3, TAB_B1)}


def out(*f):
    return data.out("extension", "results", *f)


def norm_pca(v) -> str:
    if pd.isna(v) or v == "":
        return ""
    return v if v == "modality" else str(int(float(v)))


def frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pca"] = df.pca.map(norm_pca)
    return df


def predictions() -> pd.DataFrame:
    p = pd.concat([pd.read_csv(data.out("results", "predictions.csv.gz")), pd.read_csv(out("predictions.csv.gz"))])
    return frame(p[p.frac.isna()].drop(columns="frac"))


def cond(p: pd.DataFrame, c: tuple, repeat=None) -> pd.DataFrame:
    g = p[(p.exp == c[0]) & (p.model == c[1]) & (p.fset == c[2]) & (p.pca == c[3])]
    return g.sort_values(["repeat", "id"]).reset_index(drop=True)


def loo(c: tuple) -> tuple:
    return ("E4", c[1], c[2], c[3])


def ensembles(p: pd.DataFrame, exp="E5", src=lambda c: c) -> pd.DataFrame:
    """Equal-weight probability averages on identical (repeat, specimen) rows; argmax prediction."""
    rows = []
    for name, (a, b) in ENSEMBLES.items():
        x, y = cond(p, src(a)), cond(p, src(b))
        if not len(x) or not len(y):
            continue
        assert (x[["repeat", "fold", "id", "y"]].to_numpy() == y[["repeat", "fold", "id", "y"]].to_numpy()).all()
        avg = (x[P].to_numpy() + y[P].to_numpy()) / 2
        rows.append(x[["repeat", "fold", "id", "y"]].assign(exp=exp, model=name, fset="+".join(dict.fromkeys([a[2], b[2]])), pca="",
                                                             pred=avg.argmax(1), **dict(zip(P, avg.T))))
    return pd.concat(rows, ignore_index=True)


def repeat_metrics(p: pd.DataFrame) -> pd.DataFrame:
    return metrics.per_repeat(p, KEYS, K)


def paired(rep: pd.DataFrame, a: tuple, b: tuple) -> dict:
    """Per-repeat difference b - a; mean and SD over repeats."""
    sel = lambda c: rep[(rep.exp == c[0]) & (rep.model == c[1]) & (rep.fset == c[2]) & (rep.pca == c[3])].set_index("repeat")[M]
    d = sel(b) - sel(a)
    return {f"d_{m}_{s}": getattr(d[m], s)() for m in M for s in ("mean", "std")}


def fmt(m, s):
    return "NA" if pd.isna(m) else f"{100 * m:.1f}" if pd.isna(s) else f"{100 * m:.1f} ± {100 * s:.1f}"


# ---- E5: disagreement --------------------------------------------------------------------------------------------------

def disagreement(p: pd.DataFrame, pairs: dict) -> pd.DataFrame:
    rows = []
    for name, (a, b) in pairs.items():
        x, y = cond(p, a), cond(p, b)
        if not len(x) or not len(y):
            continue
        ca, cb = x.pred.to_numpy() == x.y.to_numpy(), y.pred.to_numpy() == y.y.to_numpy()
        d = pd.DataFrame({"repeat": x.repeat, "disagree": x.pred.to_numpy() != y.pred.to_numpy(), "both_correct": ca & cb,
                          "both_wrong": ~ca & ~cb, "only_L2": ca & ~cb, "only_TabPFN": ~ca & cb})
        r = d.groupby("repeat").mean()
        rows.append({"pair": name, **{f"{c}_{s}": getattr(r[c], s)() for c in r for s in ("mean", "std")}})
    return pd.DataFrame(rows)


# ---- E6: probability scores ----------------------------------------------------------------------------------------------

def prob_scores(p: pd.DataFrame) -> pd.DataFrame:
    """Multiclass log loss (probabilities clipped at 1e-15) and Brier mean(sum((p - onehot)^2)) per repeat; probability models only."""
    p = p[~p.model.str.startswith("krr") & p[P].notna().all(axis=1)]
    pr = p[P].to_numpy()
    onehot = np.eye(K)[p.y.to_numpy()]
    s = p[KEYS + ["repeat"]].assign(log_loss=-np.log(np.clip((pr * onehot).sum(1), 1e-15, 1)), brier=((pr - onehot) ** 2).sum(1))
    r = s.groupby(KEYS + ["repeat"]).mean().groupby(KEYS)
    return r.mean().add_suffix("_mean").join(r.std().add_suffix("_std")).reset_index()


# ---- E6: bootstrap -------------------------------------------------------------------------------------------------------

def weighted_scores(W: np.ndarray, y, pred, proba) -> dict:
    """Metrics for many weightings W (draws x specimens) of one prediction set (weights = bootstrap multiplicities)."""
    n = W.sum(1)
    yo, po = np.eye(K)[y], np.eye(K)[pred]
    tp, pos, pp = W @ (yo * po), W @ yo, W @ po
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(pos + pp > 0, 2 * tp / (pos + pp), 0.0)
        rec = np.where(pos > 0, tp / pos, np.nan)
    out = {"top1": W @ (pred == y) / n, "macro_f1": f1.mean(1), "balanced_acc": np.nanmean(rec, 1)}
    if proba is not None:
        top2 = np.argsort(-proba, axis=1, kind="stable")[:, :2]
        out["top2"] = W @ (top2 == y[:, None]).any(1) / n
    return out


def bootstrap(p: pd.DataFrame, contrasts: dict, patients: pd.Series) -> pd.DataFrame:
    """Patient-level paired bootstrap: patients drawn jointly for both models and kept in every repeat; per-repeat metric
    differences averaged over repeats; 2.5/97.5 percentiles. Conditional on the saved predictions."""
    cfg = data.config()["extension"]["bootstrap"]
    ids = np.sort(p.id.unique())
    pat = patients.loc[ids].to_numpy()
    upat, inv = np.unique(pat, return_inverse=True)
    rng = np.random.default_rng(cfg["seed"])
    draws = rng.integers(0, len(upat), size=(cfg["n"], len(upat)))
    Wp = np.zeros((cfg["n"], len(upat)))
    np.add.at(Wp, (np.arange(cfg["n"])[:, None], draws), 1)
    W = Wp[:, inv]  # specimen weight = multiplicity of its patient
    full = np.ones((1, len(ids)))
    rows = []
    for name, (a, b) in contrasts.items():
        diffs, point = [], []
        for r in sorted(p.repeat.unique()):
            sa, sb = [x[x.repeat == r].set_index("id").loc[ids] for x in (cond(p, a), cond(p, b))]
            args = lambda s: (s.y.to_numpy(), s.pred.to_numpy(), s[P].to_numpy() if s[P].notna().all().all() else None)
            ba, bb = weighted_scores(W, *args(sa)), weighted_scores(W, *args(sb))
            fa, fb = weighted_scores(full, *args(sa)), weighted_scores(full, *args(sb))
            diffs.append({m: bb[m] - ba[m] for m in bb if m in ba})
            point.append({m: (fb[m] - fa[m])[0] for m in fb if m in fa})
        for m in diffs[0]:
            d = np.mean([x[m] for x in diffs], axis=0)
            rows.append({"contrast": name, "metric": m, "estimate": np.mean([x[m] for x in point]),
                         "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5), "n_boot": cfg["n"]})
    return pd.DataFrame(rows)


# ---- E6: tuning diagnostics ----------------------------------------------------------------------------------------------

def tuning(tasks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Selected-parameter frequencies, boundary selections (grid min/max, per kernel for unions) and inner-CV ties."""
    tasks = tasks[tasks.inner_fold_macro_f1.notna() & (tasks.inner_fold_macro_f1 != "null")]
    freq, bound = [], []
    for key, g in tasks.groupby(KEYS):
        cands = models.candidates(key[1])
        sel = [json.loads(s) for s in g.params]
        means = [np.mean(json.loads(s), axis=1) for s in g.inner_fold_macro_f1]
        ties = np.array([np.sum(np.isclose(m, m.max(), rtol=0, atol=1e-12)) for m in means])
        row = dict(zip(KEYS, key)) | {"n_tasks": len(g), "frac_tied": np.mean(ties > 1), "mean_n_tied": ties.mean()}
        for prm in dict.fromkeys(k for c in cands for k in c):
            vals = pd.Series([s.get(prm) for s in sel])
            freq += [dict(zip(KEYS, key)) | {"param": prm, "value": v, "count": c} for v, c in vals.value_counts(dropna=False).items()]
            if prm == "kernel":
                continue
            lo_hi = lambda s: [c[prm] for c in cands if c.get("kernel") == s.get("kernel") and prm in c]
            grid = [lo_hi(s) for s in sel]
            row[f"{prm}_at_min"] = np.mean([s.get(prm) == min(gr) if gr else False for s, gr in zip(sel, grid)])
            row[f"{prm}_at_max"] = np.mean([s.get(prm) == max(gr) if gr else False for s, gr in zip(sel, grid)])
        bound.append(row)
    return pd.DataFrame(freq), pd.DataFrame(bound)


# ---- E6: coefficient norms -----------------------------------------------------------------------------------------------

def _coef(t: Task) -> pd.DataFrame:
    rec = joblib.load(t.path)
    X, y, g, _ = evaluate.dataset(t.fset)
    tr, _ = evaluate.outer_indices(t.repeat, t.fold)
    est, _ = evaluate.fit(t.model, rec["params"], splits.inner_seed(t.repeat, t.fold), X[tr], y[tr])
    W = np.zeros((K, X.shape[1]))
    W[:, est[0].get_support()] = est[-1].coef_
    mods = data.feature_manifest().set_index("column").loc[data.feature_columns(t.fset), "modality"].to_numpy()
    rows = []
    for m in dict.fromkeys(mods):
        w = W[:, mods == m]
        rows.append({"model": t.model, "fset": t.fset, "repeat": t.repeat, "fold": t.fold, "modality": m, "n_features": w.shape[1],
                     "frobenius": np.linalg.norm(w), "frobenius_per_sqrt_p": np.linalg.norm(w) / np.sqrt(w.shape[1])})
    return pd.DataFrame(rows)


def coefficient_norms(workers=18) -> pd.DataFrame:
    """Refit the Phase I fold-selected L2/elastic-net models (coefficients were not saved) in standardized coordinates."""
    ts = [Task(e, m, fs, r, f) for m in ("logreg_l2", "logreg_enet") for e, fs in (("A", "B3"), ("B", "B1"), ("B", "B2"))
          for r in range(5) for f in range(5)]
    d = pd.concat(Parallel(n_jobs=workers)(delayed(_coef)(t) for t in ts))
    d.to_csv(out("E6_coef_norms_by_fold.csv"), index=False)
    s = d.groupby(["model", "fset", "modality"], sort=False)[["n_features", "frobenius", "frobenius_per_sqrt_p"]]
    return s.mean().join(s.std()[["frobenius", "frobenius_per_sqrt_p"]], rsuffix="_sd").reset_index()


# ---- E6: stage --------------------------------------------------------------------------------------------------------------

def stages() -> pd.Series:
    ref = pd.read_csv(data.path("delfi_reference"))[["WGS ID", "Stage at Diagnosis"]].rename(columns={"WGS ID": "id", "Stage at Diagnosis": "stage"})
    pm = data.patient_map().merge(ref, on="id", how="left", validate="one_to_one")
    assert pm.stage.notna().sum() == (pm.source == "delfi_sample_reference").sum()
    return pm.set_index("id").stage.fillna("unknown (lung monitoring)").replace({"X": "X (not staged)"})


def stage_accuracy(p: pd.DataFrame, conds: dict) -> pd.DataFrame:
    st = stages()
    rows = []
    for name, c in conds.items():
        g = cond(p, c).assign(stage=lambda d: d.id.map(st), correct=lambda d: d.pred == d.y)
        r = g.groupby(["stage", "repeat"]).correct.mean().groupby("stage")
        n = g.groupby("stage").id.nunique()
        rows += [{"model": name, "stage": s, "n_patients": n[s], "top1_mean": r.mean()[s], "top1_std": r.std()[s]} for s in n.index]
    return pd.DataFrame(rows)


# ---- per-patient OOF -----------------------------------------------------------------------------------------------------

def per_patient(p: pd.DataFrame) -> pd.DataFrame:
    pt = np.take_along_axis(p[P].to_numpy(), p.y.to_numpy()[:, None], 1)[:, 0]
    p = p.assign(correct=p.pred == p.y, p_true=np.where(p.model.str.startswith("krr"), np.nan, pt))
    pm = data.patient_map().set_index("id")
    g = p.groupby(KEYS + ["id"]).agg(n_predictions=("pred", "size"), frac_correct=("correct", "mean"), mean_p_true=("p_true", "mean"),
                                     modal_pred=("pred", lambda s: s.mode().iloc[0])).reset_index()
    classes = np.array(data.config()["classes"])
    return g.assign(patient=g.id.map(pm.patient), label=g.id.map(pm.label), modal_pred=classes[g.modal_pred])


# ---- comparison tables -------------------------------------------------------------------------------------------------------

def comparison(rep: pd.DataFrame, rows: list[tuple], refs: dict) -> pd.DataFrame:
    """Metrics (mean ± SD) for each condition plus paired differences against reference conditions."""
    s = metrics.summarize(rep, KEYS).set_index(KEYS)
    out_rows = []
    for c in rows:
        if c not in s.index:
            continue
        r = dict(zip(KEYS, c)) | {m: fmt(s.at[c, f"{m}_mean"], s.at[c, f"{m}_std"]) for m in M}
        for name, f in refs.items():
            ref = f(c)
            if ref is not None and ref != c and ref in s.index:
                d = paired(rep, ref, c)
                r |= {f"Δtop1 vs {name}": fmt(d["d_top1_mean"], d["d_top1_std"]), f"Δmacro_f1 vs {name}": fmt(d["d_macro_f1_mean"], d["d_macro_f1_std"])}
        out_rows.append(r)
    return pd.DataFrame(out_rows)


def unreduced(c):
    return ("A" if c[2] == "B3" else "B", c[1], c[2], "")


def analyze():
    cfg = data.config()["extension"]
    p = predictions()
    have_loo = (p.exp == "E4").any()
    ens = ensembles(p)
    loo_ens = ensembles(p, "E5-LOO", loo) if have_loo else ens.iloc[:0]
    pa = pd.concat([p, ens, loo_ens], ignore_index=True)
    rep = repeat_metrics(pa)
    rep.to_csv(out("metrics_by_repeat_all.csv"), index=False)
    metrics.summarize(rep, KEYS).to_csv(out("metrics_summary_all.csv"), index=False)

    # E1/E2 vs original L2 and RBF SVM on matched splits
    fsets = ("B1", "B2", "B3")
    rows = [unreduced(("", m, fs, "")) for fs in fsets for m in ("logreg_l2", "svm_rbf")]
    rows += [(e, m, fs, "") for e in ("E1", "E2") for m in cfg[e]["models"] for fs in fsets]
    comparison(rep, rows, {"L2": lambda c: unreduced(("", "logreg_l2", c[2], "")), "orig SVM": lambda c: unreduced(("", "svm_rbf", c[2], ""))}
               ).sort_values(["fset"], kind="stable").to_csv(out("E1E2_comparison.csv"), index=False)

    # E3 vs unreduced, same model and feature set
    e3 = rep[rep.exp.isin(["E3", "C1"]) & rep.model.isin(cfg["E3"]["models"])][KEYS].drop_duplicates()
    rows = [unreduced(("", m, fs, "")) for m in cfg["E3"]["models"] for fs in ("B1", "B3")] + list(e3.itertuples(index=False, name=None))
    comparison(rep, rows, {"unreduced": unreduced}).sort_values(["model", "fset"], kind="stable").to_csv(out("E3_comparison.csv"), index=False)
    t = pd.read_csv(out("tasks.csv"))
    # PCA is fitted identically for both classifiers, so keep one record per (representation, outer fold)
    ev = frame(t[(t.exp == "E3") & (t.status == "ok")]).drop_duplicates(["fset", "pca", "repeat", "fold"])
    ev = pd.DataFrame([v if isinstance(v, dict) else {"total": v} for v in ev.explained_variance.map(json.loads)]).assign(
        fset=ev.fset.values, pca=ev.pca.values)
    ev = ev.groupby(["fset", "pca"]).agg(["mean", "min", "max"]).round(3).dropna(axis=1, how="all")
    ev.columns = [f"{a}_{b}" for a, b in ev.columns]
    ev.reset_index().to_csv(out("E3_explained_variance.csv"), index=False)

    # E5
    pairs = {"L2 B1 vs TabPFN B1": (L2_B1, TAB_B1), "L2 B3 vs TabPFN B3": (L2_B3, TAB_B3), "L2 B3 vs TabPFN B1": (L2_B3, TAB_B1)}
    dis = [disagreement(p, pairs).assign(evaluation="repeated CV")]
    if have_loo:
        dis.append(disagreement(p, {k: (loo(a), loo(b)) for k, (a, b) in pairs.items()}).assign(evaluation="LOO"))
    pd.concat(dis).to_csv(out("E5_disagreement.csv"), index=False)
    rows = []
    for exp, src in [("E5", lambda c: c)] + ([("E5-LOO", loo)] if have_loo else []):
        for name, (a, b) in ENSEMBLES.items():
            e = (exp, name, "+".join(dict.fromkeys([a[2], b[2]])), "")
            s = metrics.summarize(rep[(rep.exp == e[0]) & (rep.model == e[1])], KEYS).iloc[0]
            r = {"evaluation": "LOO" if exp.endswith("LOO") else "repeated CV", "ensemble": name} | {m: fmt(s[f"{m}_mean"], s[f"{m}_std"]) for m in M}
            for lab, c in (("L2", src(a)), ("TabPFN", src(b))):
                d = paired(rep, c, e)
                r |= {f"Δtop1 vs {lab}": fmt(d["d_top1_mean"], d["d_top1_std"]), f"Δmacro_f1 vs {lab}": fmt(d["d_macro_f1_mean"], d["d_macro_f1_std"])}
            rows.append(r)
    pd.DataFrame(rows).to_csv(out("E5_ensembles.csv"), index=False)

    # E4 LOO vs published
    if have_loo:
        pub = pd.read_csv(data.out("results", "published_reference.csv")).set_index("model")
        s = metrics.summarize(rep[rep.exp.isin(["E4", "E5-LOO"])], KEYS)
        s = pd.concat([s, pd.DataFrame([{"exp": "published", "model": m, "top1_mean": pub.at[m, "top1"], "top2_mean": pub.at[m, "top2"]}
                                        for m in (data.config()["published_reference"]["model"], data.config()["published_reference"]["delfi_model"])])])
        s[["exp", "model", "fset", "pca"] + [f"{m}_mean" for m in M]].to_csv(out("E4_loo.csv"), index=False)

    # E6
    tasks = frame(pd.concat([pd.read_csv(data.out("results", "tasks.csv")), t]))
    tasks = tasks[tasks.exp.isin(["A", "B", "E1", "E2", "E3", "E4"]) & tasks.model.isin(["logreg_l2", "logreg_enet", "svm_rbf"] + list(cfg["models"]))]
    freq, bound = tuning(tasks)
    freq.to_csv(out("E6_param_frequencies.csv"), index=False)
    bound.to_csv(out("E6_boundary_ties.csv"), index=False)
    prob_scores(pa).to_csv(out("E6_logloss_brier.csv"), index=False)
    short = json.load(open(data.out("extension", "manifests", "E4_shortlist.json")))["entries"]
    kern_b3 = next(e for e in short if e["source_exp"] == "E2" and e["fset"] == "B3")
    kern_b3 = ("E2", kern_b3["model"], "B3", "")
    leading = {"L2 B1": L2_B1, "TabPFN B1": TAB_B1, "L2 B3": L2_B3, "TabPFN B3": TAB_B3, f"{kern_b3[1]} B3": kern_b3,
               "L2 B3 + TabPFN B1": ("E5", "L2 B3 + TabPFN B1", "B3+B1", "")}
    stage_accuracy(pa, leading).to_csv(out("E6_stage_accuracy.csv"), index=False)
    contrasts = {"TabPFN B1 − L2 B1": (L2_B1, TAB_B1), "TabPFN B3 − L2 B3": (L2_B3, TAB_B3), f"{kern_b3[1]} B3 − L2 B3": (L2_B3, kern_b3)}
    for name, (a, b) in ENSEMBLES.items():
        e = ("E5", name, "+".join(dict.fromkeys([a[2], b[2]])), "")
        contrasts |= {f"[{name}] − L2 {a[2]}": (a, e), f"[{name}] − TabPFN {b[2]}": (b, e)}
    bootstrap(pa[pa.exp != "E4"], contrasts, data.patient_map().set_index("id").patient).to_csv(out("E6_bootstrap.csv"), index=False)
    per_patient(pa).to_csv(out("per_patient_oof.csv.gz"), index=False, float_format="%.4g")
    coefficient_norms().to_csv(out("E6_coef_norms.csv"), index=False)
    print("analysis written to", out(""))
