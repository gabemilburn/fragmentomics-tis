"""B1/B2 validation against the published ARTEMIS-DELFI Cristiano matrices, and matched classification (Phase I code)."""
import sys
from functools import cache

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import assemble, cohorts
from .config import out, path, ROOT

sys.path.insert(0, str(ROOT.parent / "phase1"))
MATRICES = "code/cfDNA_Models/Multi_Cancer_{}/Cohorts/Cristiano_Train.csv"
GROUPS = {"cov": "cov_", "ratio": "ratio_", "zscore": "zscore_", "states": "states_", "histone": ("H3K", "H4K")}


@cache
def published() -> pd.DataFrame:
    """Union of the ARTEMIS TOO (226) and detection (423) matrices, indexed by PGDX id (identical shared values)."""
    t = pd.read_csv(path("artemis") / MATRICES.format("TissueOfOrigin"), index_col="id").drop(columns="Unnamed: 0", errors="ignore")
    d = pd.read_csv(path("artemis") / MATRICES.format("Detection"), index_col="id").drop(columns="Unnamed: 0", errors="ignore")
    return pd.concat([d, t.loc[~t.index.isin(d.index)]])


def cols(df: pd.DataFrame, group: str) -> list[str]:
    return [c for c in df.columns if c.startswith(GROUPS[group])]


@cache
def matched() -> pd.DataFrame:
    """Cristiano FinaleDB runs with a published row: one run per PGDX (deepest run for duplicated specimens)."""
    m = cohorts.manifest()
    m = m[m.pgdx.isin(published().index)].sort_values("frags_hg19", ascending=False)
    return m.drop_duplicates("pgdx").set_index("entry")


def healthy_panel() -> list[str]:
    """Cristiano DELFI-423 healthy controls in FinaleDB (reproduction reference for arm z-scores)."""
    m = matched()
    return m.index[m.in_delfi423 & (m.label == "Healthy")].tolist()


def arm_reference(pre: pd.DataFrame, panel: list[str] | None) -> pd.DataFrame:
    """z-scores vs ref54 (panel=None) or vs a cohort healthy panel, leave-one-out for panel members (.loo.zscore)."""
    arm = pre.filter(like="armmean_")
    if panel is None:
        return assemble.zscores(arm, assemble.ref54_arm_stats())
    inp = arm.index.isin(panel)
    P = arm.to_numpy()[inp]
    n = len(P)
    z = assemble.zscores(arm, pd.DataFrame({"mean": P.mean(0), "sd": P.std(0, ddof=1)}, index=arm.columns.str.replace("armmean_", "")))
    loo_mean = (P.sum(0) - P) / (n - 1)
    loo_sd = np.sqrt(((P ** 2).sum(0) - P ** 2 - (n - 1) * loo_mean ** 2) / (n - 2))
    z.loc[inp] = (P - loo_mean) / loo_sd
    return z


def reconstructed(variant: str = "cristiano_healthy") -> pd.DataFrame:
    """Reconstructed B1 (cov_, ratio_, zscore_) + B2 for matched Cristiano runs, rows indexed by PGDX."""
    pre = pd.read_parquet(out("features", "b1_prereference.parquet"))
    epi = pd.read_parquet(out("features", "b2_epi.parquet"))
    z = arm_reference(pre, None if variant == "ref54" else healthy_panel())
    x = pd.concat([pre.filter(regex="^(cov|ratio)_"), z, epi], axis=1)
    m = matched()
    x = x.loc[x.index.intersection(m.index)]
    return x.set_axis(m.loc[x.index, "pgdx"])


def agreement(ours: pd.DataFrame, pub: pd.DataFrame, group: str) -> tuple[dict, pd.DataFrame]:
    c = cols(pub, group)
    A, B = ours[c].to_numpy(float), pub.loc[ours.index, c].to_numpy(float)
    feat = pd.DataFrame({"feature": c, "pearson": [np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
                                                   for a, b in zip(A.T, B.T)],
                         "spearman": [spearmanr(a, b).statistic for a, b in zip(A.T, B.T)],
                         "rmse": np.sqrt(((A - B) ** 2).mean(0)), "pub_sd": B.std(0, ddof=1),
                         "mean_diff": (A - B).mean(0), "sd_ratio": A.std(0, ddof=1) / B.std(0, ddof=1)})
    feat["nrmse"] = feat.rmse / feat.pub_sd
    centred = A - (A - B).mean(0)
    prof = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(A, B)])
    prof_c = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(centred, B)])
    summ = {"group": group, "n_samples": len(ours), "n_features": len(c), "missing": int(np.isnan(A).sum()),
            "constant_pub": int((B.std(0) == 0).sum()), "constant_ours": int((A.std(0) == 0).sum()),
            "featurewise_pearson_median": np.nanmedian(feat.pearson), "featurewise_pearson_q10": np.nanquantile(feat.pearson, 0.1),
            "featurewise_spearman_median": np.nanmedian(feat.spearman),
            "samplewise_r_median": np.median(prof), "samplewise_r_q10": np.quantile(prof, 0.1),
            "samplewise_r_after_bin_offset_median": np.median(prof_c),
            "rmse": float(np.sqrt(((A - B) ** 2).mean())), "nrmse_median": np.nanmedian(feat.nrmse),
            "abs_mean_diff_median": np.median(np.abs(feat.mean_diff)), "sd_ratio_median": np.nanmedian(feat.sd_ratio)}
    return summ, feat


def compare() -> pd.DataFrame:
    pub = published()
    rows, feats = [], []
    for variant in ("cristiano_healthy", "ref54"):
        ours = reconstructed(variant)
        for g in (GROUPS if variant == "cristiano_healthy" else ["zscore"]):
            s, f = agreement(ours, pub, g)
            rows.append(s | {"zscore_reference": variant if g == "zscore" else "n/a"})
            feats.append(f.assign(group=g, zscore_reference=variant if g == "zscore" else "n/a"))
    summary = pd.DataFrame(rows)
    summary.to_csv(out("validation", "agreement_summary.csv"), index=False)
    pd.concat(feats).to_csv(out("validation", "agreement_features.csv"), index=False)
    plots(reconstructed(), pub, pd.concat(feats))
    return summary


def plots(ours: pd.DataFrame, pub: pd.DataFrame, feats: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = feats[feats.zscore_reference.isin(["n/a", "cristiano_healthy"])]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for g, d in f.groupby("group"):
        ax[0].hist(d.pearson.dropna(), bins=40, histtype="step", label=g, density=True)
    ax[0].set(xlabel="feature-wise Pearson r (across patients)", title="Agreement per feature"); ax[0].legend()
    d = f[f.group == "cov"].reset_index(drop=True)
    ax[1].plot(d.mean_diff.to_numpy(), lw=0.8); ax[1].set(xlabel="cov_ bin", ylabel="mean(ours - published)", title="Common cov offset by bin")
    d = f[f.group == "zscore"]
    ax[2].bar(range(len(d)), d.pearson); ax[2].set_xticks(range(len(d)), [c.replace("zscore_", "") for c in d.feature], rotation=90, fontsize=6)
    ax[2].set(ylabel="Pearson r", title="Arm z-scores (Cristiano healthy reference)")
    fig.tight_layout(); fig.savefig(out("validation", "agreement_overview.png"), dpi=130); plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(12, 11))
    for row, g in zip(axes, ["cov", "ratio", "zscore"]):
        d = f[f.group == g].sort_values("pearson").dropna(subset=["pearson"])
        for a, (lab, i) in zip(row, [("worst", 0), ("median", len(d) // 2), ("best", len(d) - 1)]):
            c = d.feature.iloc[i]
            a.scatter(pub.loc[ours.index, c], ours[c], s=6, alpha=0.6)
            a.set(title=f"{c} ({lab}, r={d.pearson.iloc[i]:.2f})", xlabel="published", ylabel="reconstructed")
    fig.tight_layout(); fig.savefig(out("validation", "agreement_scatter.png"), dpi=110); plt.close(fig)


# --- matched classification -----------------------------------------------------------------------------------

def classification(models=("logreg_l2", "tabpfn"), groups=("cov", "ratio", "zscore"), tag: str = "") -> pd.DataFrame:
    """Phase I saved folds restricted to TOO specimens present in FinaleDB; same partitions for both matrices."""
    from p1 import data as p1data, metrics
    from p1.evaluate import Task, fit, tune
    p1cfg = p1data.config()
    classes = p1cfg["classes"]
    folds = pd.read_csv(ROOT.parent / "phase1/outputs/manifests/outer_splits.csv")
    pub = published()
    rec = reconstructed()
    too = pd.read_csv(path("artemis") / MATRICES.format("TissueOfOrigin"), usecols=["id", "Tumor_Type"]).set_index("id")
    ids = [i for i in too.index if i in rec.index]
    folds = folds[folds.id.isin(ids)]
    b1 = [c for g in groups for c in cols(pub, g)]
    mats = {"published": pub.loc[ids, b1].to_numpy(float), "reconstructed": rec.loc[ids, b1].to_numpy(float)}
    preds = []
    for (r, f), g in folds.groupby(["repeat", "fold"]):
        g = g.set_index("id").loc[ids]
        tr, te = np.flatnonzero(g.split == "train"), np.flatnonzero(g.split == "test")
        y = np.array([classes.index(t) for t in too.loc[ids, "Tumor_Type"]])
        grp = g.patient.to_numpy()
        seed = 1000 + 10 * r + f
        for mdl in models:
            fitted = {}
            for name, X in mats.items():
                t = Task("B", mdl, "B1", r, f)
                params = tune(t, X[tr], y[tr], grp[tr], seed)[0] if mdl == "logreg_l2" else {}
                fitted[name] = fit(mdl, params, seed, X[tr], y[tr])[0]
            # diagnostic: train on published rows of training patients, predict reconstructed rows of disjoint test patients
            for name, est, Xte in (("published", fitted["published"], mats["published"]),
                                   ("reconstructed", fitted["reconstructed"], mats["reconstructed"]),
                                   ("transfer_pub_to_rec", fitted["published"], mats["reconstructed"])):
                p = est.predict_proba(Xte[te])
                preds.append(pd.DataFrame({"matrix": name, "model": mdl, "repeat": r, "fold": f, "id": np.array(ids)[te],
                                           "y": y[te], "pred": p.argmax(1)}).join(pd.DataFrame(p, columns=[f"p{i}" for i in range(len(classes))])))
        print(f"partition {r}/{f} done", flush=True)
    pred = pd.concat(preds)
    pred.to_csv(out("validation", f"classification_predictions{tag}.csv"), index=False)
    rep = metrics.per_repeat(pred, ["matrix", "model"], len(classes))
    rep.to_csv(out("validation", f"classification_per_repeat{tag}.csv"), index=False)
    summ = metrics.summarize(rep, ["matrix", "model"])
    diff = metrics.paired(rep, "matrix", "published", "reconstructed", ["model"])
    summ.to_csv(out("validation", f"classification_summary{tag}.csv"), index=False)
    diff.to_csv(out("validation", f"classification_paired{tag}.csv"), index=False)
    return summ, diff
