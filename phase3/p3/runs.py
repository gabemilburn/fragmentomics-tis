"""Experiment registry: every pretraining run and every evaluated predictor/ensemble, by name."""
from .evaluate import Ensemble, LRPredictor, PFNPredictor, TabPFNPredictor
from .train import Run

RUNS = {r.name: r for r in [
    Run("smoke", {"latent": 1.0}, tasks=6_400),
    # Experiment B screening: one prior family each, 100k tasks, default 0.83M-parameter model
    *[Run(f"s_{p}", {p: 1.0}) for p in ("latent", "latent_disc", "emp", "bio", "ref_disc", "ref", "canc")],
    # A2: generic SCM prior, same budget
    Run("s_generic", {"generic": 1.0}),
    # Column scale: no per-column standardization, or standardization plus a log-scale embedding
    Run("s_latent_nocn", {"latent": 1.0}, model=dict(dim=128, heads=4, hidden=256, layers=4, max_classes=10, col_norm=False)),
    Run("s_latent_se", {"latent": 1.0}, model=dict(dim=128, heads=4, hidden=256, layers=4, max_classes=10, scale_emb=True)),
    # Patient-level (row) tokens: 3.5M params, far cheaper per task than cell tokens
    Run("s_row", {"latent": 1.0}, model=dict(arch="row"), tasks=300_000, batch=64, lr=5e-4, warmup=200),
    # B6 hybrids: mixture of the real-background and latent priors; curriculum from generic SCM tasks to latent
    Run("m_hybrid", {"latent": 0.4, "ref": 0.2, "bio": 0.2, "canc": 0.2}),
    Run("c_gen2lat", {"generic": 1.0, "latent": 0.0}, priors_end={"generic": 0.0, "latent": 1.0}),
    Run("m_lat_gen", {"latent": 0.8, "generic": 0.2}),
    # Focused latent prior: always 7 classes, ARTEMIS-like context sizes, effect sizes around the real difficulty
    # (LR probe ~0.45-0.75 vs ~0.65 on ARTEMIS)
    Run("s_focus", {"latent": 1.0}, prior_overrides={"latent": {"effect": (0.3, 0.9)}},
        task=dict(n_train=(110, 190), classes=(7, 7), p_max_classes=1.0), tasks=200_000),
    # canc with healthy-referenced scaling in pretraining too (no per-task standardization; centre-only before PCA)
    Run("s_canc_h", {"canc": 1.0}, prior_overrides={"canc": {"task_std": False}}, task=dict(scale=False)),
    Run("l_canc", {"canc": 1.0}, tasks=300_000),
    # independent seeds of s_canc (seed ensemble)
    *[Run(f"s_canc_s{i}", {"canc": 1.0}, seed=i) for i in (1, 2, 3)],
    # focused task distribution on the two best prior families, long run
    Run("l_focus_mix", {"latent": 0.5, "canc": 0.5}, prior_overrides={"latent": {"effect": (0.3, 0.9)}},
        task=dict(n_train=(110, 190), classes=(7, 7), p_max_classes=1.0), tasks=500_000),
    # Round 2: longer pretraining and a wider/deeper model on the best screening prior
    Run("l_latent", {"latent": 1.0}, tasks=500_000),
    Run("l_latent_wide", {"latent": 1.0}, tasks=500_000,
        model=dict(dim=192, heads=6, hidden=384, layers=6, max_classes=10, col_norm=True)),
]}


def _pfn(run, tasks, rep, **kw):
    from . import data
    return PFNPredictor(data.STORE / "runs" / run / f"ckpt_{tasks:07d}.pt", rep, **kw)


def _ft(run, tasks, rep, **kw):
    from .finetune import FineTunePredictor
    return FineTunePredictor(_pfn(run, tasks, rep), **kw)


ENSEMBLES = {
    "lr_ref": lambda: (LRPredictor(), {"kind": "reference"}),
    **{f"tabpfn_pca{k}": (lambda k=k: (TabPFNPredictor(k), {"kind": f"reference: TabPFN-3.5 (Phase I config), PCA-{k}"}))
       for k in (50, 100, 125)},
    # fold-local fine-tuning of s_latent@80k (pca100) on tasks from the partition's training rows
    **{f"ft_lat_s{s}_lr{lr}{'_np' if p is None else ''}": (lambda s=s, lr=lr, p=p: (
        _ft("s_latent", 80_000, "pca100", steps=s, lr=lr, prior=p), {"kind": f"finetune steps={s} lr={lr} prior={p}"}))
       for s, lr, p in [(300, 1e-4, "latent"), (300, 3e-5, "latent"), (300, 1e-4, None), (1000, 3e-5, "latent")]},
    "bag_lat": lambda: (_pfn("s_latent", 80_000, "pca100", bags=16), {"kind": "s_latent@80k pca100, 16 feature bags x0.7"}),
}
