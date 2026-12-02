"""Experiment registry: every pretraining run and every evaluated predictor/ensemble, by name."""
from .evaluate import Ensemble, LRPredictor, PFNPredictor
from .train import Run

RUNS = {r.name: r for r in [
    Run("smoke", {"latent": 1.0}, tasks=6_400),
    # Experiment B screening: one prior family each, 100k tasks, default 0.83M-parameter model
    *[Run(f"s_{p}", {p: 1.0}) for p in ("latent", "latent_disc", "emp", "bio", "ref_disc", "ref")],
    # A2: generic SCM prior, same budget
    Run("s_generic", {"generic": 1.0}),
]}


def _pfn(run, tasks, rep, n_perm=16):
    from . import data
    return PFNPredictor(data.STORE / "runs" / run / f"ckpt_{tasks:07d}.pt", rep, n_perm)


ENSEMBLES = {
    "lr_ref": lambda: (LRPredictor(), {"kind": "reference"}),
}
