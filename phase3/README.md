# Phase III — nanoTabPFN for ARTEMIS tissue of origin

Spec: `../nanoTabPFN-plan.md`. Report: `REPORT_PFN.md`. Running log: `LOG.md`. Prior library: `PRIORS.md`.
Leaderboard: `LEADERBOARD.md` (generated).

Package `p3`, run from `phase3/` with the shared venv `../.venv` (PyTorch 2.x with CUDA, scikit-learn, pandas,
matplotlib; Phase I package `../phase1/p1` provides data loaders, saved partitions and metric definitions).

| module | role |
|---|---|
| `data.py` | ARTEMIS TOO cohort (Phase I loaders), saved outer/inner partitions, independent reference pool, healthy scaling |
| `priors.py` | batched GPU priors: backgrounds (latent / emp / ref) x class signals x labels |
| `registry.py` | named prior families |
| `generic.py`, `vendor/` | generic SCM prior (nanoTabICL prior from TFM-Playground), dumped once to shards |
| `prep.py` | train-local standardize / healthy-referenced centring -> PCA, shared by synthetic tasks and real folds |
| `tasks.py` | prior draws -> model batches; mixtures and curricula |
| `model.py` | cell-token PFN (nanoTabPFN-style), row-token PFN |
| `train.py` | pretraining loop (bf16, AdamW, cosine, geometric checkpoints) |
| `evaluate.py` | predictors (PFN, LR, TabPFN-3.5 reference), development and full repeated-CV protocols, metrics |
| `finetune.py` | fold-local fine-tuning (tested, not used) |
| `runs.py` | experiment registry: every pretraining run, every evaluated predictor / ensemble, the finalists |
| `compare.py` | paired patient-level bootstrap against Phase I predictions |
| `report.py` | leaderboard and figures |
| `cli.py` | `train`, `dev`, `full`, `blend` |

Checkpoints and synthetic dumps live outside git in `/home/ubuntu/fragmentomics/p3_store/` (`runs/<run>/ckpt_*.pt`,
`generic_scm/`, `dev_pred/`). The checkpoints used by the finalists are also committed in `checkpoints/` (3.4 MB each).

## Reproduce

```bash
cd phase3
PY=../.venv/bin/python
$PY -m p3.generic --shards 1600                 # only for the generic-prior baseline (s_generic)
$PY -m p3.cli train l_latent s_focus s_canc     # pretraining runs used by the finalists (runs.py)
$PY -m p3.cli dev l_latent --ckpts all --reps pca125 hpca50 hpca100 hpca125   # development protocol
$PY -m p3.cli full F_latent_long F_ens3         # finalists on the 25 saved outer partitions
./queue.sh <run>...                              # train + dev in sequence (REPS env var picks representations)
./blend.sh <stored dev prediction>...            # equal-weight blend on the development protocol
```

To evaluate the committed checkpoints without retraining, copy `checkpoints/<run>_<ckpt>.pt` to
`p3_store/runs/<run>/<ckpt>.pt`.
