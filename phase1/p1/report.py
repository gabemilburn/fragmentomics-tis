"""Tables and figures for the Phase I report (reads outputs/results)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import data, metrics

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
LABEL = {"majority": "Majority", "logreg_l2": "LogReg L2", "logreg_enet": "LogReg EN", "svm_rbf": "RBF SVM",
         "random_forest": "Random forest", "xgboost": "XGBoost", "catboost": "CatBoost", "mlp": "MLP", "tabpfn": "TabPFN"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True})


def fmt(mean, sd):
    return "NA" if pd.isna(mean) else f"{100 * mean:.1f} ± {100 * sd:.1f}"


def table(summary: pd.DataFrame, index: str, cols=("top1", "macro_f1", "top2", "balanced_acc", "auroc")) -> pd.DataFrame:
    t = pd.DataFrame({c: [fmt(m, s) for m, s in zip(summary[f"{c}_mean"], summary[f"{c}_std"])] for c in cols})
    t.insert(0, index, summary[index].map(LABEL).fillna(summary[index]).values)
    return t


def save(fig, name):
    fig.savefig(data.out("figures", name), dpi=200, bbox_inches="tight")
    plt.close(fig)


def models_present(df):
    return [m for m in LABEL if m in set(df.model)]


def fig_a(s: pd.DataFrame, ref: float):
    s = s.set_index("model").loc[models_present(s)]
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(6, 0.42 * len(s) + 1))
    for off, m, c, lab in [(-0.18, "top1", BLUE, "Top-1 accuracy"), (0.18, "macro_f1", ORANGE, "Macro-F1")]:
        ax.barh(y + off, s[f"{m}_mean"], height=0.34, xerr=s[f"{m}_std"], color=c, label=lab,
                error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": GREY})
    ax.axvline(ref, color=GREY, ls="--", lw=1)
    ax.text(ref, 1.01, f"Published ARTEMIS–DELFI top-1 {100 * ref:.1f}% (LOO, different protocol)", fontsize=7, color=GREY,
            ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.set_yticks(y, [LABEL[m] for m in s.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean over 5 repeats of 5-fold grouped CV (bars: ± repeat SD)")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", visible=False)
    save(fig, "A_model_comparison.png")


def fig_confusion(preds: pd.DataFrame, classes: list[str]):
    ms = [m for m in models_present(preds) if m != "majority"]
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(len(ms) / ncol)), ncol, figsize=(3.1 * ncol, 3.1 * np.ceil(len(ms) / ncol)), squeeze=False)
    short = [c[:5] for c in classes]
    for ax, m in zip(axes.flat, ms):
        g = preds[preds.model == m]
        cm = confusion_matrix(g.y, g.pred, labels=range(len(classes)))
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="white" if cm[i, j] / cm[i].sum() > 0.5 else "#191919")
        ax.set_title(LABEL[m])
        ax.set_xticks(range(len(classes)), short, rotation=90, fontsize=7)
        ax.set_yticks(range(len(classes)), short, fontsize=7)
        ax.grid(False)
    for ax in axes.flat[len(ms):]:
        ax.axis("off")
    fig.supxlabel("Predicted class")
    fig.supylabel("True class")
    fig.suptitle("Experiment A confusion matrices: counts summed over 5 repeats (each specimen tested 5×); shading = row proportion", fontsize=9)
    fig.tight_layout()
    save(fig, "A_confusion_matrices.png")


def fig_b(s: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(8, 0.4 * s.model.nunique() + 1.2))
    for ax, m in zip(axes, metrics.PRIMARY):
        p = s.pivot(index="model", columns="fset", values=f"{m}_mean").loc[models_present(s)]
        lo, hi = p.min().min() - 0.03, p.max().max()
        ax.imshow(p, cmap="Blues", vmin=lo, vmax=hi, aspect="auto")
        for i, j in np.ndindex(p.shape):
            v = p.iat[i, j]
            ax.text(j, i, f"{100 * v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > (lo + hi) / 2 else "#191919")
        ax.set_xticks(range(p.shape[1]), [f"{c}\n({len(data.feature_columns(c))})" for c in p.columns])
        ax.set_yticks(range(p.shape[0]), [LABEL[x] for x in p.index])
        ax.set_title({"top1": "Top-1 accuracy (%)", "macro_f1": "Macro-F1 (%)"}[m])
        ax.grid(False)
    fig.tight_layout()
    save(fig, "B_feature_sets.png")


def small_multiples(df: pd.DataFrame, x: str, name: str, xlabel: str, base: pd.DataFrame | None, logx=False):
    ms = models_present(df)
    ncol = 3
    fig, axes = plt.subplots(int(np.ceil(len(ms) / ncol)), ncol, figsize=(9, 2.3 * np.ceil(len(ms) / ncol)), sharey=True, squeeze=False)
    for ax, mdl in zip(axes.flat, ms):
        g = df[df.model == mdl].sort_values(x)
        for m, c, lab in [("top1", BLUE, "Top-1"), ("macro_f1", ORANGE, "Macro-F1")]:
            ax.errorbar(g[x], g[f"{m}_mean"], yerr=g[f"{m}_std"], color=c, lw=2, marker="o", ms=4, capsize=2, label=lab)
            if base is not None and mdl in set(base.model):
                ax.axhline(base.set_index("model").at[mdl, f"{m}_mean"], color=c, ls=":", lw=1)
        ax.set_title(LABEL[mdl])
        if logx:
            ax.set_xscale("log")
            ax.set_xticks(sorted(g[x].unique()), [str(int(v)) for v in sorted(g[x].unique())])
            ax.minorticks_off()
        ax.set_ylim(0, 0.85)
    for ax in axes.flat[len(ms):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=7)
    fig.supxlabel(xlabel)
    fig.tight_layout()
    save(fig, name)


def report():
    cfg = data.config()
    res = lambda f: pd.read_csv(data.out("results", f))
    summ, rep, tasks = res("metrics_summary.csv"), res("metrics_by_repeat.csv"), res("tasks.csv")
    preds = pd.read_csv(data.out("results", "predictions.csv.gz"))
    pub = res("published_reference.csv").set_index("model")
    ref = pub.at[cfg["published_reference"]["model"], "top1"]
    out = {}

    a = summ[summ.exp == "A"]
    fig_a(a, ref)
    fig_confusion(preds[preds.exp == "A"], cfg["classes"])
    rt = tasks[tasks.exp == "A"].groupby("model")[["tune_s", "fit_s", "predict_s"]].mean().round(2).reset_index()
    out["A"] = table(a.set_index("model").loc[models_present(a)].reset_index(), "model").merge(
        rt.assign(model=rt.model.map(LABEL)), on="model", how="left")

    b = pd.concat([summ[summ.exp == "B"], a.assign(fset="B3")])
    b = b[b.model != "majority"]
    fig_b(b)
    rb = pd.concat([rep[rep.exp == "B"], rep[rep.exp == "A"].assign(fset="B3")])
    rb = rb[rb.model.isin(b.model)]
    diffs = pd.concat([metrics.paired(rb, "fset", x, y, ["model"]) for x, y in [("B1", "B2"), ("B2", "B3"), ("B1", "B3")]])
    diffs.to_csv(data.out("results", "B_paired_differences.csv"), index=False)
    out["B_abs"] = b.pivot(index="model", columns="fset", values="top1_mean").loc[models_present(b)].mul(100).round(1).rename(index=LABEL).reset_index()
    out["B_abs_f1"] = b.pivot(index="model", columns="fset", values="macro_f1_mean").loc[models_present(b)].mul(100).round(1).rename(index=LABEL).reset_index()
    out["B_diff"] = pd.DataFrame({"model": diffs.model.map(LABEL), "contrast": diffs.contrast,
                                  "Δ top-1": [fmt(m, s) for m, s in zip(diffs.top1_mean, diffs.top1_std)],
                                  "Δ macro-F1": [fmt(m, s) for m, s in zip(diffs.macro_f1_mean, diffs.macro_f1_std)]})

    c1 = summ[summ.exp == "C1"]
    if len(c1):
        small_multiples(c1, "pca", "C1_pca.png", "PCA components (dotted: unreduced, tuned A result)", a, logx=True)
        ev = tasks[tasks.exp == "C1"].groupby("pca").explained_variance.agg(["mean", "min", "max"]).round(3).reset_index()
        out["C1_ev"] = ev
        rc = pd.concat([rep[rep.exp == "C1"], rep[(rep.exp == "A") & (rep.model != "majority")].assign(pca=0)])
        d1 = pd.concat([metrics.paired(rc, "pca", 0, p, ["model"]) for p in data.config()["experiments"]["C1"]["pca"]])
        d1.to_csv(data.out("results", "C1_paired_differences_vs_A.csv"), index=False)
        pcs = data.config()["experiments"]["C1"]["pca"]
        out["C1_diff"] = (d1.pivot(index="model", columns="contrast", values="top1_mean").loc[models_present(d1), [f"{p}-0" for p in pcs]]
                          .mul(100).round(1).rename(index=LABEL, columns=lambda c: f"PCA{c[:-2]} − A").reset_index())
        out["C1"] = c1.pivot(index="model", columns="pca", values="top1_mean").loc[models_present(c1)].mul(100).round(1).rename(index=LABEL).reset_index()
    c2 = summ[summ.exp == "C2"]
    if len(c2):
        n = tasks[tasks.exp == "C2"].groupby("frac").n_train_patients.mean()
        c2 = c2.assign(n_patients=c2.frac.map(n))
        small_multiples(c2, "n_patients", "C2_learning_curves.png", "Mean training patients per outer fold (fixed reference configurations)", None)
        out["C2_n"] = tasks[tasks.exp == "C2"].groupby("frac")[["n_train_patients", "n_train_specimens"]].agg(["min", "max"]).reset_index()
        out["C2"] = c2.pivot(index="model", columns="frac", values="top1_mean").loc[models_present(c2)].mul(100).round(1).rename(index=LABEL).reset_index()
        out["C2_f1"] = c2.pivot(index="model", columns="frac", values="macro_f1_mean").loc[models_present(c2)].mul(100).round(1).rename(index=LABEL).reset_index()
    pub_t = pub.loc[[cfg["published_reference"]["model"], cfg["published_reference"]["delfi_model"]]].reset_index()
    out["published"] = pub_t.assign(top1=(100 * pub_t.top1).round(1), top2=(100 * pub_t.top2).round(1))
    for k, v in out.items():
        v.to_csv(data.out("results", "tables", f"{k}.csv"), index=False)
    print({k: len(v) for k, v in out.items()})
