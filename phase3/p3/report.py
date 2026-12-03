"""LEADERBOARD.md and figures from outputs/dev_results.csv, outputs/full_results.csv and outputs/runs/*.json."""
import json

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from . import data  # noqa: E402

FIG = data.OUT / "figures"
PHASE1_REF = [  # Phase I / extension repeated-CV top-1 (%) on B3, same 25 partitions
    ("L2 logistic regression", 68.3), ("Elastic net", 68.4), ("Gaussian KRR", 68.8), ("MLP", 67.5),
    ("TabPFN-3.5 unreduced", 66.6), ("TabPFN-3.5 PCA-125", 69.3)]


def runs() -> pd.DataFrame:
    rows = []
    for p in sorted((data.OUT / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        rows.append(dict(run=r["run"]["name"], priors="+".join(r["run"]["priors"]), params=r["params"],
                         train_min=r["train_seconds"] / 60, peak_gb=r["peak_gpu_gb"], tasks_seen=r["tasks_seen"],
                         model=json.dumps(r["run"]["model"]), curve=r["curve"]))
    return pd.DataFrame(rows)


def dev() -> pd.DataFrame:
    d = pd.read_csv(data.OUT / "dev_results.csv")
    return d.drop_duplicates(["run", "tasks", "rep", "n_perm"], keep="last")


def fmt_pct(x):
    return f"{100 * x:.1f}"


def leaderboard():
    d, rr = dev(), runs()
    pfn = d[d.tasks.notna()].merge(rr[["run", "priors", "params", "train_min"]], on="run", how="left")
    best = pfn.sort_values("inner_acc", ascending=False).drop_duplicates("run")
    lines = ["# Leaderboard", "",
             "Development protocol (repeat 0): **inner** = mean accuracy over the 15 inner validations inside the five "
             "repeat-0 outer training sets (the selection metric); **outer-0** = repeat-0 outer accuracy (reported, "
             "not used for selection). Full = 25 saved outer partitions, mean ± SD over 5 repeats. "
             "All numbers are exploratory: the cohort has been analysed repeatedly.", "",
             "## Development: best checkpoint x representation per pretraining run", "",
             "| run | prior(s) | params | train min | tasks | rep | inner acc | inner log loss | outer-0 acc |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in best.iterrows():
        lines.append(f"| {r.run} | {r.priors} | {r.params / 1e6:.2f}M | {r.train_min:.1f} | {int(r.tasks):,} | {r.rep} | "
                     f"{fmt_pct(r.inner_acc)} ± {fmt_pct(r.inner_acc_se)} | {r.inner_logloss:.3f} | {fmt_pct(r.outer0_acc)} |")
    other = d[d.tasks.isna()].sort_values("inner_acc", ascending=False)
    if len(other):
        lines += ["", "## Development: references and ensembles", "",
                  "| name | inner acc | inner log loss | outer-0 acc |", "|---|---|---|---|"]
        lines += [f"| {r.run} | {fmt_pct(r.inner_acc)} ± {fmt_pct(r.inner_acc_se)} | {r.inner_logloss:.3f} | "
                  f"{fmt_pct(r.outer0_acc)} |" for _, r in other.iterrows()]
    full_csv = data.OUT / "full_results.csv"
    if full_csv.exists():
        f = pd.read_csv(full_csv).drop_duplicates("name", keep="last").sort_values("top1_mean", ascending=False)
        cols = ["top1", "macro_f1", "top2", "balanced_acc", "auroc"]
        lines += ["", "## Full repeated CV (25 outer folds)", "",
                  "| name | kind | " + " | ".join(cols) + " | log loss | Brier |", "|---|---|" + "---|" * (len(cols) + 2)]
        for _, r in f.iterrows():
            cells = [f"{fmt_pct(r[c + '_mean'])} ± {fmt_pct(r[c + '_std'])}" for c in cols]
            lines.append(f"| {r['name']} | {r.get('kind', '')} | " + " | ".join(cells) +
                         f" | {r.logloss_mean:.3f} | {r.brier_mean:.3f} |")
        lines += ["", "Phase I references (same partitions, top-1): " +
                  ", ".join(f"{n} {v}" for n, v in PHASE1_REF) + "."]
    (data.ROOT / "LEADERBOARD.md").write_text("\n".join(lines) + "\n")


def fig_training_curves(run_names, rep="pca100", name="training_curves"):
    d = dev()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for run in run_names:
        s = d[(d.run == run) & (d.rep == rep)].sort_values("tasks")
        if len(s):
            ax.plot(s.tasks, 100 * s.inner_acc, marker="o", label=run)
    ax.set(xscale="log", xlabel="synthetic tasks seen", ylabel="dev inner accuracy (%)", title=f"Pretraining duration ({rep})")
    ax.axhline(65.0, color="grey", ls=":", lw=1)
    ax.legend(fontsize=7)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=150)


def fig_bars(run_names, name, title):
    d = dev()
    best = d[d.run.isin(run_names)].sort_values("inner_acc").drop_duplicates("run", keep="last").set_index("run")
    best = best.reindex([r for r in run_names if r in best.index])
    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(best) + 1.2))
    ax.barh(best.index, 100 * best.inner_acc, xerr=100 * best.inner_acc_se, color="#4C72B0")
    ax.set(xlabel="dev inner accuracy (%), best checkpoint x rep", title=title, xlim=(25, 75))
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)


def fig_rep_compare(run_names, name="representation"):
    """Best dev inner accuracy per run on fold-standardized PCA ('pca*') vs healthy-referenced PCA ('hpca*')."""
    d = dev()
    d = d[d.run.isin(run_names) & d.rep.str.match(r"^h?pca\d+$")]
    best = d.assign(kind=np.where(d.rep.str.startswith("h"), "healthy-referenced PCA", "fold-standardized PCA")) \
        .groupby(["run", "kind"]).inner_acc.max().unstack()
    best = best.dropna().reindex([r for r in run_names if r in best.dropna().index])
    fig, ax = plt.subplots(figsize=(6.5, 0.4 * len(best) + 1.2))
    y = np.arange(len(best))
    for j, (col, c) in enumerate(zip(best.columns, ["#4C72B0", "#DD8452"])):
        ax.barh(y + 0.4 * j - 0.2, 100 * best[col], height=0.4, color=c, label=col)
    ax.set(yticks=y, yticklabels=best.index, xlim=(55, 72), xlabel="dev inner accuracy (%), best checkpoint x k")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)


def fig_cost(name="cost_vs_accuracy"):
    d, rr = dev(), runs()
    best = d.sort_values("inner_acc").drop_duplicates("run", keep="last").merge(rr, on="run")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for big, c, lab in [(False, "#4C72B0", "cell tokens, 0.83M params"), (True, "#DD8452", "row tokens, 3.5M params")]:
        s = best[(best.params > 2e6) == big]
        ax.scatter(s.train_min, 100 * s.inner_acc, color=c, label=lab)
    for _, r in best.iterrows():
        ax.annotate(r.run, (r.train_min, 100 * r.inner_acc), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xticks([3, 10, 30, 60])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set(xlabel="pretraining wall-clock minutes (H100, often shared by 2-3 runs)", ylabel="dev inner accuracy (%)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)


def fig_confusion(names):
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    for ax, n in zip(np.atleast_1d(axes), names):
        p = pd.read_csv(data.OUT / "full_pred" / f"{n}.csv.gz")
        p = p[p.stage == "outer"]
        cm = confusion_matrix(p.y, p.pred, labels=range(data.K), normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(data.K):
            for j in range(data.K):
                ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
        ticks = [c[:5] for c in data.CLASSES]
        ax.set(xticks=range(data.K), yticks=range(data.K), xticklabels=ticks, yticklabels=ticks, title=n,
               xlabel="predicted", ylabel="true")
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "confusion.png", dpi=150)
