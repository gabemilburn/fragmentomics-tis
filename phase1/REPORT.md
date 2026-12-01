# Phase I results: tabular classifiers on ARTEMIS–DELFI tissue of origin

Seven-class tissue-of-origin prediction on the published ARTEMIS–DELFI Cristiano matrix (226 specimens, 2,322 features).
Protocol as specified in `../phase1_fragmentomics_experiment_overview.md`:

- **Outer CV:** 5 repeats × 5-fold `StratifiedGroupKFold` grouped by patient (25 partitions, the same for every condition).
- **Tuning:** 3-fold grouped inner CV with up to 12 sampled candidates, selected by macro-F1.
- **Metrics:** computed on each repeat's concatenated held-out predictions and reported as mean ± SD over the 5 repeats. The SD reflects repeat-to-repeat variation, not a confidence interval.

All 2,325 tasks completed: 0 failures and 0 unavailable cells. Machine-readable results are in `outputs/results/`, and protocol details and decisions are in `README.md` and `LOG.md`.

## Data and audit

- 226 specimens resolve to **226 distinct patients**, so every patient group is a singleton:
  - 207 via DELFI `sample_reference.csv`;
  - 19 lung-monitoring specimens via ARTEMIS `Lung_Monitoring/dynamics.csv`.
- Patient-balanced metrics are therefore identical to specimen-level metrics.
- Labels agree with both sources and with `audit/cristiano_id_map.csv`.
- All 2,322 features are finite, and none is constant.
- Feature manifest by modality:

  | Modality | Columns |
  |---|---:|
  | `cov` | 473 |
  | `ratio` | 473 |
  | `zscore` | 39 |
  | `states` | 420 |
  | histone | 131 |
  | repeat k-mer families (`Expected.csv`, total_kmers > 1000) | 786 |

  This gives B1 = 985, B2 = 1,536, B3 = 2,322, with B1 ⊂ B2 ⊂ B3.
- The `states` and histone columns are GC-corrected fragment coverage in 1 Mb bins chosen from external annotations (`05_epi_pipeline`). This is consistent with the "reasonably inferred" definition of B2, so the working partition was kept.
- **Published references**, recomputed from the shipped leave-one-out scores over all 226 specimens:

  | Model | Top-1 | Top-2 |
  |---|---:|---:|
  | ARTEMIS–DELFI ensemble | 65.9% | 80.1% |
  | DELFI-only | 62.8% | 78.3% |
  | ARTEMIS-only | 57.1% | — |

  These come from a different protocol (leave-one-out, different tuning), so they are context only and not a matched baseline.

## A. Classifier comparison, all 2,322 features

| Model | Top-1 | Macro-F1 | Top-2 | Balanced acc. | Macro AUROC | Tune (s/fold) | Fit (s/fold) |
|---|---|---|---|---|---|---:|---:|
| Majority | 23.9 ± 0.0 | 5.5 ± 0.0 | 38.9 ± 0.0 | 14.3 ± 0.0 | 48.3 ± 0.0 | – | 0.0 |
| LogReg L2 | **68.3 ± 1.6** | **67.1 ± 1.6** | **83.5 ± 2.0** | 66.8 ± 1.7 | 91.9 ± 0.7 | 2 | 0.1 |
| LogReg elastic net | **68.4 ± 1.7** | **67.0 ± 1.6** | 83.1 ± 1.1 | **67.0 ± 1.8** | **92.3 ± 0.3** | 132 | 9 |
| RBF SVM (sigmoid-calibrated) | 64.5 ± 1.5 | 62.2 ± 1.9 | 81.4 ± 1.9 | 62.3 ± 1.8 | 88.0 ± 1.0 | 1 | 0.3 |
| Random forest | 60.1 ± 0.9 | 58.1 ± 1.0 | 77.9 ± 0.9 | 57.4 ± 0.9 | 87.9 ± 0.4 | 112 | 6 |
| XGBoost | 60.6 ± 1.3 | 58.6 ± 1.5 | 77.3 ± 1.1 | 58.2 ± 1.3 | 88.3 ± 0.4 | 486 | 34 |
| CatBoost | 63.8 ± 1.6 | 62.2 ± 1.9 | 79.4 ± 2.1 | 61.1 ± 1.8 | 88.9 ± 0.6 | 4,459 | 241 |
| MLP | 67.5 ± 3.1 | 66.0 ± 3.2 | 82.3 ± 1.2 | 66.1 ± 3.3 | 91.9 ± 0.9 | 65 | 5 |
| TabPFN-3.5 | 66.6 ± 1.3 | 65.1 ± 1.4 | 81.2 ± 1.9 | 65.1 ± 1.4 | 91.1 ± 0.6 | – | 3 (GPU) |
| *Published ARTEMIS–DELFI (LOO, different protocol)* | *65.9* | – | *80.1* | – | – | – | – |

The table reports % mean ± SD over repeats. Runtimes are means per outer fold on one CPU thread, except TabPFN, which runs on an H100.

![A](outputs/figures/A_model_comparison.png)
![Confusion](outputs/figures/A_confusion_matrices.png)

- **Ranking.** Regularised linear models, the MLP and TabPFN form a top group within about 2 points of each other (66.6–68.4% top-1), roughly at or above the published ensemble. Tree ensembles trail by 4–8 points: random forest 60.1, XGBoost 60.6, CatBoost 63.8. CatBoost costs about 34× the compute of elastic net (about 2,000× that of L2 logistic regression) for a lower score.
- **Per-class recall** for the top group:

  | Class | Recall |
  |---|---|
  | Breast | 81–83% |
  | Gastric | 72–76% |
  | Pancreatic | 69–71% |
  | Colorectal | 64–73% |
  | Cholangiocarcinoma | 66–70% |
  | Ovarian | 60–62% |
  | Lung | 37–43% (24% for SVM) |

  - The most common confusions are lung → breast, ovarian → breast, and cholangiocarcinoma ↔ pancreatic.
  - Lung recall is the same for the 12 original Cristiano lung specimens and the 19 lung-monitoring specimens, so the added specimens are not the cause.
- **Tuning diagnostics.** MLP always reaches the fixed 300-epoch limit (`ConvergenceWarning`, expected by design). The SVM picks the grid corner C=100, gamma=0.1×scale in 22 of 25 folds; the grid was not expanded. Tied best inner scores, resolved by candidate order, occurred in 21/75 elastic-net and 18/75 random-forest tuning runs. No logistic-regression convergence retries were needed.

## B. Nested feature-availability groups

Top-1 / macro-F1 (%), mean over repeats. The B3 column reuses Experiment A.

| Model | B1 (985) | B2 (1,536) | B3 (2,322) |
|---|---|---|---|
| LogReg L2 | 62.6 / 62.1 | 63.5 / 62.6 | 68.3 / 67.1 |
| LogReg EN | 63.1 / 62.3 | 63.5 / 62.6 | 68.4 / 67.0 |
| RBF SVM | 59.5 / 57.8 | 61.4 / 60.5 | 64.5 / 62.2 |
| Random forest | 58.6 / 58.0 | 57.4 / 56.7 | 60.1 / 58.1 |
| XGBoost | 59.2 / 58.4 | 58.2 / 57.7 | 60.6 / 58.6 |
| CatBoost | 59.7 / 58.9 | 59.4 / 59.3 | 63.8 / 62.2 |
| MLP | 63.0 / 62.6 | 63.5 / 63.0 | 67.5 / 66.0 |
| TabPFN | **67.1 / 66.8** | 64.3 / 63.9 | 66.6 / 65.1 |

Paired differences in top-1 (percentage points, mean ± SD over the 5 repeats, same folds; `outputs/results/B_paired_differences.csv`):

| Model | B2 − B1 | B3 − B2 | B3 − B1 |
|---|---|---|---|
| LogReg L2 | +0.9 ± 2.0 | +4.9 ± 1.1 | +5.8 ± 2.3 |
| LogReg EN | +0.4 ± 1.1 | +5.0 ± 1.3 | +5.3 ± 2.4 |
| RBF SVM | +1.9 ± 1.6 | +3.1 ± 1.0 | +5.0 ± 2.2 |
| Random forest | −1.2 ± 1.5 | +2.7 ± 1.8 | +1.5 ± 2.9 |
| XGBoost | −1.0 ± 2.9 | +2.4 ± 2.6 | +1.4 ± 2.0 |
| CatBoost | −0.4 ± 3.1 | +4.4 ± 2.4 | +4.1 ± 2.6 |
| MLP | +0.4 ± 2.3 | +4.1 ± 4.4 | +4.5 ± 2.3 |
| TabPFN | −2.7 ± 1.0 | +2.3 ± 0.9 | −0.4 ± 0.8 |

![B](outputs/figures/B_feature_sets.png)

- **Adding the chromatin features (B2 − B1)** changes performance by about 0 for every model except two: SVM gains about 2 points, and TabPFN loses 2.7 ± 1.0. The 551 states and histone coverage features add little predictive value over the DELFI-style coverage, ratio and z-score features.
- **Adding the repeat k-mers (B3 − B2)** helps every model, by 2–5 points. The k-mers need read sequence, so they are not recoverable from FinaleDB coordinates. Feature dimension also changes between sets, so this is predictive value of the released feature set, not a causal modality effect.
- **TabPFN is the exception.** On the FinaleDB-recoverable B1 set it is the best model at 67.1% top-1 / 66.8% macro-F1, about 4 points above the next model on B1, and it gains nothing from B2 or B3 (B3 − B1 = −0.4 ± 0.8). On B1 alone it matches the best B3 linear models within about 1 point.

## C1. PCA dimensionality

These runs use fixed hyperparameters: each fold reuses the configuration chosen in A, with no re-tuning per dimension. The pipeline is standardise → PCA, fitted on the training data only. Explained variance (training data, mean): 59.6% at 10 components, 75.2% at 25, 83.8% at 50, 92.6% at 100.

Top-1 (%) by number of components; the last column is the unreduced A result.

| Model | 10 | 25 | 50 | 100 | Unreduced (A) |
|---|---|---|---|---|---|
| LogReg L2 | 60.9 | 60.4 | 63.9 | 66.6 | 68.3 |
| LogReg EN | 60.9 | 65.3 | 65.1 | 66.8 | 68.4 |
| RBF SVM | 57.0 | 61.7 | 61.9 | 61.7 | 64.5 |
| Random forest | 53.5 | 59.2 | 59.0 | 58.7 | 60.1 |
| XGBoost | 54.2 | 59.2 | 59.6 | 58.3 | 60.6 |
| CatBoost | 56.1 | 62.1 | 59.8 | 61.2 | 63.8 |
| MLP | 54.2 | 59.9 | 60.7 | 63.1 | 67.5 |
| TabPFN | 63.7 | 68.1 | 69.1 | 69.0 | 66.6 |

![C1](outputs/figures/C1_pca.png)

- **PCA lowers performance for every model except TabPFN.** Paired top-1 differences from A, at 25, 50 and 100 components:
  - −1 to −8 points for the CPU models (`outputs/results/C1_paired_differences_vs_A.csv`);
  - 10 components costs 6–13 points.
- **TabPFN gains 1.4–2.5 points at 25–100 components.** It is the only model whose fixed configuration does not depend on the representation. This fits the B result that TabPFN does better with fewer, denser features. It is one pre-specified sensitivity grid, so 69.1% should not be read as a tuned optimum.

## C2. Learning curves

These runs use the fixed reference configuration for every model and training fraction. Patient subsets are nested and stratified by class within each outer training set; the test folds are unchanged. Realised training patients (= specimens): 45–47 at 25%, 89–92 at 50%, 134–136 at 75%, 180–181 at 100%. Group-aware SVM calibration was feasible at every size.

Top-1 (%) by training fraction:

| Model | 25% | 50% | 75% | 100% (reference config) |
|---|---|---|---|---|
| Majority | 23.9 | 23.9 | 23.9 | 23.9 |
| LogReg L2 | **55.1** | **62.7** | **66.5** | **68.6** |
| LogReg EN | 50.2 | 58.8 | 62.2 | 66.1 |
| RBF SVM | 36.3 | 43.6 | 50.5 | 54.7 |
| Random forest | 50.4 | 54.2 | 57.3 | 59.7 |
| XGBoost | 48.1 | 54.3 | 57.8 | 60.5 |
| CatBoost | 46.5 | 52.1 | 56.8 | 59.8 |
| MLP | 53.5 | 59.7 | 63.7 | 66.7 |
| TabPFN | 53.5 | 59.8 | 64.0 | 66.6 |

![C2](outputs/figures/C2_learning_curves.png)

- **No curve has flattened.** Going from about 135 to about 180 training patients still adds 2–4 points for every learned model, so a larger cohort should help.
- **Sample efficiency.** L2 logistic regression, TabPFN and the MLP are the most sample-efficient. Tree ensembles lag at every size.
- **The SVM's reference configuration (C=1) is poor** at 54.7% at 100%, against 64.5% when tuned in A. SVM performance depends on tuning more than any other model's here. For the other models the reference configuration at 100% is within about 2 points of the tuned A result, except CatBoost (59.8 against 63.8). These points are labelled as reference-configuration results, not tuned A results.

## Limitations

- **Small cohort.** 226 specimens across 7 classes, the smallest with 25, and 2,322 features. Repeat SDs (1–3 points) are of the same order as many between-model differences, and no significance testing was done.
- **The reference is not a matched comparison.** The published number comes from leave-one-out with a different tuning procedure, so "at or above the published ensemble" is descriptive only.
- **Cohort-level preprocessing in the released features.** The released matrix may include preprocessing across the whole cohort, such as the healthy-reference normalisation of the z-scores and per-sample scaling of the epi bins, that cannot be undone. Our own transforms are strictly fold-local.
- **B-group recoverability from FinaleDB is a working hypothesis.** It has not been verified; Phase II will test it.
- **Tuning diagnostics.** The SVM's frequent choice of the grid corner and the tied inner scores for elastic net and random forest suggest the fixed grids are coarse. They were deliberately not expanded.
- **No external validation.** All results are internal cross-validation on a single cohort, with no claim of external validity or clinical utility.

## Summary for Phase II

1. On features recoverable from FinaleDB (B1), **TabPFN-3.5 is the strongest model** at about 67% top-1 / 67% macro-F1, already matching the published full-feature ARTEMIS–DELFI ensemble. It needs no tuning and costs about 3 s per fit on GPU. L2 logistic regression (about 63% on B1) is the cheap, well-behaved linear baseline.
2. **Chromatin-annotated coverage (B2) adds essentially nothing over B1.** Phase II re-extraction can concentrate on getting the DELFI-style coverage, ratio and z-score features right.
3. **Repeat k-mers (B3) add 2–5 points for most models**, but not for TabPFN. This gain is unlikely to be recoverable from coordinates alone.
4. **Gradient-boosted trees are not worth their cost here.** CatBoost needs about 75 CPU-minutes per tuned fold and still trails the linear models.
5. **Performance is still rising with more training patients.** Pooling cohorts in Phase II is likely to help more than model choice.
