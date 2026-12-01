"""Figures and markdown tables for the Phase I extension (reads outputs/extension/results)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data, models
from .analysis import KEYS, norm_pca, out
from .report import BLUE, GREY, LABEL as BASE, ORANGE

LABEL = BASE | {"svm_rbf": "RBF SVM (orig. grid)", "svm_rbf_wide": "RBF SVM (expanded)", "svm_linear": "Linear SVM",
                **{f"{f}_{k}": f"{f.upper()} {k}" for f in ("krr", "klr") for k in ("linear", "rbf", "laplacian")},
                "krr_auto": "KRR inner-selected", "klr_auto": "KLR inner-selected"}
GREEN = "#2a9d5c"


def save(fig, name):
    fig.savefig(data.out("extension", "figures", name), dpi=200, bbox_inches="tight")
    plt.close(fig)


def summary() -> pd.DataFrame:
    s = pd.read_csv(out("metrics_summary_all.csv"))
    s["pca"] = s.pca.map(norm_pca)
    return s


def pick(s, exp, model, fset, pca=""):
    r = s[(s.exp == exp) & (s.model == model) & (s.fset == fset) & (s.pca == pca)]
    return r.iloc[0] if len(r) else None


def fig_kernels(s):
    rows = [("A|B", "logreg_l2"), ("A|B", "svm_rbf")] + [("E1", m) for m in data.config()["extension"]["E1"]["models"]] + \
           [("E2", m) for m in data.config()["extension"]["E2"]["models"]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for ax, fs in zip(axes, ("B1", "B2", "B3")):
        recs = [pick(s, ("A" if fs == "B3" else "B") if e == "A|B" else e, m, fs) for e, m in rows]
        y = np.arange(len(rows))
        for off, met, c, lab in [(-0.15, "top1", BLUE, "Top-1"), (0.15, "macro_f1", ORANGE, "Macro-F1")]:
            ax.errorbar([r[f"{met}_mean"] for r in recs], y + off, xerr=[r[f"{met}_std"] for r in recs], fmt="o", ms=4, color=c,
                        capsize=2, elinewidth=0.8, label=lab)
        ax.axvline(recs[0]["top1_mean"], color=GREY, ls="--", lw=1)
        ax.set_title(f"{fs} ({len(data.feature_columns(fs))} features)")
        ax.set_yticks(y, [LABEL[m] for _, m in rows])
        ax.invert_yaxis()
        ax.set_xlim(0.5, 0.75)
        ax.grid(axis="y", visible=False)
    axes[0].legend(frameon=False, loc="lower left", fontsize=7)
    fig.supxlabel("Mean over 5 repeats of the saved 5-fold partitions (± repeat SD); dashed: L2 logistic top-1")
    fig.tight_layout()
    save(fig, "E1E2_kernel_models.png")


def fig_pca(s):
    cfg = data.config()["extension"]["E3"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, fs in zip(axes, ("B1", "B3")):
        lines = [("logreg_l2", "E3", BLUE, "L2 (C retuned)", "-"), ("tabpfn", "E3" if fs == "B1" else "C1", ORANGE, "TabPFN", "-")]
        if fs == "B3":
            lines.insert(1, ("logreg_l2", "C1", BLUE, "L2 (C1: C fixed from A)", ":"))
        for m, e, c, lab, ls in lines:
            pts = [(p, pick(s, e, m, fs, str(p))) for p in cfg["pca"]] + [(cfg["controls"][fs], pick(s, "E3", m, fs, str(cfg["controls"][fs])))]
            pts = sorted((p, r) for p, r in pts if r is not None)
            ax.errorbar([p for p, _ in pts], [r.top1_mean for _, r in pts], yerr=[r.top1_std for _, r in pts], color=c, ls=ls, marker="o",
                        ms=4, capsize=2, lw=1.6, label=lab)
            mod = pick(s, "E3", m, fs, "modality")
            if mod is not None and ls == "-":
                ax.errorbar([cfg["controls"][fs] * 1.06], [mod.top1_mean], yerr=[mod.top1_std], color=c, marker="D", ms=6, mfc="white",
                            capsize=2, ls="none", label=f"{lab.split(' (')[0]} modality-wise PCA")
            base = pick(s, "A" if fs == "B3" else "B", m, fs)
            if ls == "-":
                ax.axhline(base.top1_mean, color=c, ls="--", lw=0.9)
        ax.set_xscale("log")
        ticks = sorted(cfg["pca"] + [cfg["controls"][fs]])
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_title(f"{fs}: top-1 vs principal components (dashed: unreduced)")
        ax.set_xlabel("Components (diamond: modality-wise allocation, same total)")
    axes[0].set_ylabel("Top-1 accuracy")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "E3_pca.png")


def fig_tuning():
    f = pd.read_csv(out("E6_param_frequencies.csv"))
    f["pca"] = f.pca.map(norm_pca)
    f["cond"] = f.exp + " " + f.model.map(LABEL) + " " + f.fset + np.where(f.pca != "", " PCA" + f.pca, "")
    n_folds = f.groupby(["cond", "param"])["count"].sum().groupby("cond").max()
    panels = [("L2 logistic: C", f.model == "logreg_l2", "C"), ("Elastic net: C", f.model == "logreg_enet", "C"),
              ("Elastic net: l1_ratio", f.model == "logreg_enet", "l1_ratio"),
              ("RBF SVM: C", f.model.isin(["svm_rbf", "svm_rbf_wide"]), "C"), ("RBF SVM: gamma multiplier", f.model.isin(["svm_rbf", "svm_rbf_wide"]), "gamma_mult"),
              ("KRR: lambda", f.model.str.startswith("krr"), "lam"), ("KLR: lambda", f.model.str.startswith("klr"), "lam"),
              ("Kernel bandwidth multiplier", f.model.str.match(r"k[rl]r_(rbf|laplacian|auto)"), "gamma_mult"),
              ("Inner-selected kernel", f.model.str.endswith("_auto"), "kernel")]
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    for ax, (title, mask, prm) in zip(axes.flat, panels):
        g = f[mask & (f.param == prm)]
        grid = sorted({c[prm] for m in g.model.unique() for c in models.candidates(m) if prm in c}, key=lambda v: (isinstance(v, str), v))
        t = g.dropna(subset=["value"]).assign(value=lambda d: d.value.map(label)).pivot_table(
            index="cond", columns="value", values="count", aggfunc="sum", fill_value=0)
        t = t.reindex(columns=[label(v) for v in grid], fill_value=0).div(n_folds[t.index], axis=0)
        ax.imshow(t, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i, j in np.ndindex(t.shape):
            if t.iat[i, j] > 0:
                ax.text(j, i, f"{t.iat[i, j]:.2f}".lstrip("0") if t.iat[i, j] >= 0.005 else "<.01", ha="center", va="center", fontsize=6,
                        color="white" if t.iat[i, j] > 0.5 else "#191919")
        ax.set_xticks(range(t.shape[1]), t.columns, rotation=45, fontsize=7)
        ax.set_yticks(range(t.shape[0]), t.index, fontsize=6)
        ax.set_title(title)
        ax.grid(False)
    fig.suptitle("Fraction of outer folds (25; 226 for E4 LOO) selecting each grid value (full grids shown; bandwidth rows of inner-selected models\n"
                 "omit folds that chose the linear kernel)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "E6_tuning.png")


def label(v) -> str:
    try:
        return f"{float(v):g}"
    except ValueError:
        return v


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = [" | ".join("" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + [f"| {r} |" for r in rows]) + "\n"


def report():
    s = summary()
    fig_kernels(s)
    fig_pca(s)
    fig_tuning()
    tables = {f: pd.read_csv(out(f"{f}.csv")) for f in
              ("E1E2_comparison", "E3_comparison", "E3_explained_variance", "E5_disagreement", "E5_ensembles", "E6_bootstrap",
               "E6_boundary_ties", "E6_coef_norms", "E6_stage_accuracy", "E6_logloss_brier")}
    if out("E4_loo.csv").exists():
        tables["E4_loo"] = pd.read_csv(out("E4_loo.csv"))
    tables["E4_shortlist"] = pd.DataFrame(json.load(open(data.out("extension", "manifests", "E4_shortlist.json")))["entries"])
    t = pd.read_csv(out("tasks.csv"))
    tables["runtimes"] = t.groupby(["exp", "model"]).agg(tasks=("status", "size"), ok=("status", lambda x: (x == "ok").sum()),
                                                         tune_s=("tune_s", "mean"), fit_s=("fit_s", "mean"), predict_s=("predict_s", "mean"),
                                                         retries=("retries", "sum"), warnings=("n_warnings", "sum")).round(2).reset_index()
    tables["failures"] = t[t.status != "ok"].groupby(["exp", "model", "fset", "pca", "status"]).size().rename("tasks").reset_index()
    for k, v in tables.items():
        if "pca" in v:
            v["pca"] = v.pca.map(norm_pca)
        data.out("extension", "results", "tables", f"{k}.md").write_text(md(v))
    print(sorted(tables))
