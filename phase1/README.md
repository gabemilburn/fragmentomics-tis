# Phase I: tabular classifiers on ARTEMIS–DELFI fragmentomics

Implements `../phase1_fragmentomics_experiment_overview.md`: seven-class tissue-of-origin prediction on the published
ARTEMIS–DELFI matrix (226 specimens × 2,322 features) with repeated patient-grouped nested CV.
Results and interpretation: [`REPORT.md`](REPORT.md). Progress and deviations: [`LOG.md`](LOG.md).
Extension (E1–E6: expanded SVM, kernel ridge/logistic, PCA, LOOCV, ensembles, diagnostics): [`REPORT_EXTENSION.md`](REPORT_EXTENSION.md);
run with `python -m p1.cli run E1 E2 E3`, `ext-collect`, `ext-select`, `run E4`, `ext-collect`, `ext-analyze`, `ext-report` (outputs in `outputs/extension/`).

## Setup

```bash
cd fragmentomics-tis
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r phase1/requirements.txt
export TABPFN_TOKEN=...   # Prior Labs key after accepting the TabPFN license (weights then cached locally)
```

Data are read in place from the ARTEMIS repository checkout (`config.yaml: paths.artemis`, GPL-3.0) and
`delfi_scripts/sample_reference.csv`; nothing is copied or redistributed.

## Run

```bash
cd phase1
python -m p1.cli prepare                 # audit, feature manifest, patient map, split + learning-curve manifests, candidate lists
python -m pytest                         # leakage, class alignment, feature-count, nesting tests
python -m p1.cli run A B                 # Experiment A (B3) and B (B1, B2); CPU models in parallel, TabPFN on GPU
python -m p1.cli run C1 C2               # C1 needs A's selected hyperparameters
python -m p1.cli collect                 # predictions, metrics, task log, environment -> outputs/results
python -m p1.cli report                  # tables + figures -> outputs/results/tables, outputs/figures
```

`--models ...` restricts models, `--workers N` sets CPU processes (one thread each). Every task
(experiment, model, feature set, repeat, fold, PCA dimension, fraction) is cached in `outputs/cache/`, so interrupted runs
resume; failures are written as `*.failed.pkl` and retried on the next run.

## Layout

| Path | Content |
|---|---|
| `config.yaml` | paths, classes, feature groups, seeds, grids, reference configurations |
| `p1/data.py` | loading, feature manifest, patient mapping, integrity audit |
| `p1/splits.py` | outer/inner `StratifiedGroupKFold`, nested learning-curve subsets, split verification |
| `p1/models.py` | model factory, fold-local pipelines, sampled candidate lists |
| `p1/evaluate.py` | one task: inner tuning (macro-F1) → refit → single outer prediction; SVM group-aware calibration |
| `p1/metrics.py`, `p1/collect.py` | repeat-level metrics, aggregation, published reference |
| `p1/report.py` | figures and tables |
| `outputs/manifests/` | `audit.json`, `patient_map.csv`, `feature_manifest.csv`, `outer_splits.csv`, `learning_curve_subsets.csv`, `candidates.json` |
| `outputs/results/` | `predictions.csv.gz` (held-out class + 7 probabilities per specimen/task), `tasks.csv` (params, inner scores, runtime, warnings, patient counts), `metrics_*.csv`, `B_paired_differences.csv`, `C1_paired_differences_vs_A.csv`, `published_reference.csv`, `environment.json`, `tables/` |
| `outputs/figures/` | report figures |

## Protocol decisions fixed before model fitting

- Class order: alphabetical (`config.yaml: classes`); every probability column is aligned to it and asserted.
- Per-fold seed `1000 + 10*repeat + fold` (zero-based) is used for the inner splits, the SVM calibration splits,
  learning-curve patient shuffling and every stochastic model.
- `VarianceThreshold(0)` is applied first for every model (no column is constant in the full data, so it is a no-op
  unless a training subset has one). Scaling only for logistic regression, SVM and MLP; PCA (C1) is
  VarianceThreshold → StandardScaler → PCA(full SVD) for every model, with no further scaler.
- Candidate lists: reference configuration first, then 11 configurations sampled without replacement (seed 2026) from the
  rest of the grid (all candidates when the grid has ≤ 12). Ties go to the earliest candidate.
- SVM: `gamma = mult / (p · Var(X_train))` computed on the representation the SVC is fitted on. Tuning uses uncalibrated
  predictions; final probabilities come from sigmoid `CalibratedClassifierCV(ensemble=False)` wrapping the full pipeline,
  with the fold's three patient-disjoint inner splits. If those splits cannot contain all classes, the predeclared fallback
  is uncalibrated SVC class predictions with probability metrics reported as NA.
- Logistic regression (sklearn 1.9): `penalty` is deprecated; L2 is `l1_ratio=0`, elastic net is `l1_ratio∈(0,1)` with
  saga. Both are multinomial by default. On a `ConvergenceWarning` one retry at twice `max_iter` is made and logged.
- Metrics: computed on the concatenated held-out predictions of each repeat; mean ± SD over the 5 repeats. Every patient
  has exactly one specimen, so patient-balanced metrics are identical to specimen-level metrics and are not reported separately.
