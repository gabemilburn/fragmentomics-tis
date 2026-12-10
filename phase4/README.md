# Phase IV — new datasets with the Phase I–III roster

Plan: `PLAN.md`. Report: `REPORT.md`. Running log: `LOG.md`. Settings: `config.yaml`.

Package `p4`, run from `phase4/` with the shared venv `../.venv` (adds `openpyxl` for the Adalsteinsson supplement).
It imports the Phase I (`p1`: model roster, grids, kernels, inner/outer splits, metrics), Phase II (`p2`: FinaleDB
download + extraction pipeline, B2 assembly, ref54 healthy panel) and Phase III (`p3`: frozen PFN checkpoints,
train-scaled PCA) packages unchanged.

| module | role |
|---|---|
| `config.py` | `config.yaml`, paths, puts `p1`–`p3` on the import path |
| `features.py` | the 1,536-column B2 schema from extraction arrays, with the sparse-bin rule (`features.min_bin_fragments`) |
| `thin.py` | uniform thinning to the Adalsteinsson median depth before extraction (three seeds, one pass per file) |
| `cohorts.py` | specimen tables: Cristiano–FinaleDB, Bie/TEANA, Adalsteinsson (FinaleDB × SRA × Supplementary Data 1, primary draw) |
| `data.py` | `prepare(run)` → `outputs/<run>/data/`; `load(run)` → `Dataset` (matrix, specimens, partitions) |
| `evaluate.py` | one task = (run, model, repeat, fold); Phase I tuning/calibration, fold-local imputation, cached records |
| `pfn.py` | frozen nanoTabPFN checkpoints on any table: rank-capped PCA, label permutations, stratified context blocks |
| `teana.py` | TEANA-Top-style one-vs-rest gradient boosting (Bie reference) |
| `collect.py` | predictions, blends, repeat-level metrics, paired depth table, bootstrap intervals, univariate baselines |
| `report.py` | markdown tables (`outputs/results/tables.md`) |
| `cli.py` | `thin`, `extract-adal`, `prepare`, `run`, `collect` |

## Reproduce

```bash
cd phase4
PY=../.venv/bin/python
$PY -m p4.cli thin                       # 222 Cristiano runs: download, thin (seeds 1-3), extract, delete  -> cache/thin/
$PY -m p4.cli extract-adal               # 528 Adalsteinsson primary ULP draws, full depth               -> ../phase2/cache/
$PY -m p4.cli prepare cristiano_full cristiano_s1 cristiano_s2 cristiano_s3 bie adalsteinsson
$PY -m p4.cli run cristiano_full         # then the other runs; cached per task in outputs/<run>/cache/
$PY -m p4.cli collect                    # outputs/results/
$PY -m pytest -q
```

Full-depth Cristiano reads the Phase II cache (`../phase2/cache/`); `features.b2` reproduces Phase II's B2 matrix exactly
there (tested). Bie is read in place from the TEANA release (CC BY-NC-ND): no Bie features or specimen tables are
committed, only results.

## Outputs

- `outputs/<run>/data/`: `features.parquet` (FinaleDB runs), `specimens.csv`, `splits.csv` (every partition, one row per
  specimen × repeat × fold), `feature_manifest.csv`, `qc.json`.
- `outputs/results/`: `predictions_<run>.csv.gz` (per-specimen probabilities for every model, blend, repeat and fold),
  `metrics_by_repeat_<run>.csv`, `summary_<run>.csv`, `tasks_<run>.csv` (chosen parameters, runtimes, PFN context use),
  `depth_paired.csv`, `published_cristiano.csv`, `adalsteinsson_univariate.csv`, `model_settings.json`, `tables.md`.
- `metadata/adalsteinsson_runs.csv`: every FinaleDB Adalsteinsson run with its SRA subject, library, paper QC status,
  tumour fraction, first-time-point flag and the primary-draw choice.
- `outputs/logs/`: extraction logs (`thin_log.jsonl`, `adalsteinsson_extraction_log.jsonl`).
