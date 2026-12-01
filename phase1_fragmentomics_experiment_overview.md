# Phase I: Benchmarking tabular classifiers on ARTEMIS–DELFI fragmentomics

## 1. Objective and scope

Compare general-purpose supervised classifiers on the published ARTEMIS–DELFI WGS feature matrix for seven-class cancer tissue-of-origin prediction. Assess (A) classifier performance, (B) the incremental value of feature modalities beyond those available from FinaleDB, and (C) sensitivity to feature dimensionality and training sample size. This is a lightweight exploratory project, not a publication-scale benchmark. Do not extract new sequencing features, request data, retrain the original R ensemble, add datasets, or introduce new architectures in Phase I.

Paper: [Genome-wide repeat landscapes in cancer and cell-free DNA (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11323656/). [Code](https://github.com/cancer-genomics/artemis2024) · [Archived code and data](https://zenodo.org/records/10627372).

## 2. Data and reference results

Use the already downloaded repository under `/home/ubuntu/fragmentomics/data/` (locate the existing checkout rather than downloading again). Paths below are relative to the ARTEMIS repository.

- Primary input: `code/cfDNA_Models/Multi_Cancer_TissueOfOrigin/Cohorts/Cristiano_Train.csv`.
- Published predictions: `data/Cristiano_TOO/Results/Cross_Validation_scores.csv`.
- Optional annotation for repeat features: `data/Kmer_Distributions/Expected.csv`.
- Patient mapping: use the existing `audit/cristiano_id_map.csv` from the audit; supplement it with the original sample annotations or FinaleDB metadata for extra lung-monitoring samples as needed.

The audit reports 226 cancer samples, 2,322 numerical features, no missing values, and seven classes: breast 54, pancreatic 34, lung 31, ovarian 28, gastric 27, colorectal 27, cholangiocarcinoma 25. The matrix includes 207 original Cristiano cancer samples and 19 additional lung-monitoring specimens. The count of independent patients must be verified; 226 is a specimen count, not necessarily a patient count.

Use `Tumor_Type` as the target and `id` only for joining metadata. Exclude identifiers, patient information, clinical metadata, labels and any derived target information from predictors. Verify unique sample IDs, numeric finite inputs, class counts, feature assignments and patient mapping. Stop and report unexpected discrepancies rather than silently dropping or imputing records.

Published reference values from the agent's audit of the supplied cross-validation predictions:

| Model / evaluation population | Top-1 | Top-2 |
|---|---:|---:|
| ARTEMIS–DELFI ensemble, all 226 cancer specimens | 65.9% | Not verified |
| ARTEMIS–DELFI ensemble, detected subset | 68.1% | 82.9% |
| DELFI-only base learner, all cancer specimens | 62.8% | Not verified |
| DELFI-only, detected subset | 64.3% | 80.5% |
| ARTEMIS-only | 57.1% | Not verified |

The main reference is 65.9% unconditional top-1 accuracy, from the original leave-one-out predictions, not a matched comparison to our repeated grouped CV. Do not use the detected subset or train a cancer detection model. The original predictions may also have different patient-grouping properties. Show the reference as context, not as a statistically comparable baseline or proof of superiority.

## 3. Fixed evaluation protocol (all experiments)

### 3.1 Patient groups and outer folds

1. Resolve each specimen to a biological patient ID, including all additional lung-monitoring specimens. Check that repeated draws and technical replicates share a group, and that labels are consistent within patient. Do not infer unique patients merely from distinct sequencing IDs. If mapping cannot be verified, stop and report the unresolved IDs; do not fall back to ungrouped splitting for those specimens.
2. Use `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` with seeds `[42, 43, 44, 45, 46]` for five repeats, i.e. 25 outer train/test partitions. Stratify on cancer type while keeping all samples of a patient together. If every group is a singleton, this grouped splitter is still acceptable.
3. Verify no patient occurs in both train and test, each fold contains all seven classes, and each specimen is tested once per repeat. Verify that every outer training partition supports three inner grouped folds with all classes. If infeasible, report and reduce the number of folds only as necessary, documenting the common revised protocol before running models.
4. Save a single split manifest with sample ID, patient ID, class, repeat, fold and train/test assignment. Reuse these exact outer splits across all models, feature sets, PCA dimensions and learning curves.

### 3.2 Inner tuning

Use three-fold `StratifiedGroupKFold` on each outer training set, with shuffle and deterministic seed `1000 + 10*repeat + fold` (zero-based). Select hyperparameters by mean inner validation **macro-F1**. Refit the selected pipeline on the full outer training set, then predict the outer test set exactly once. Use deterministic tie breaking (first candidate in the saved candidate list). Save inner scores and chosen configurations.

For each tunable model use at most 12 configurations (including the specified reference configuration), sampled without replacement from the discrete grids below using seed 2026. Generate one list per model and reuse across outer folds and feature sets. If a grid has fewer than 12 combinations, evaluate all. Do not use Bayesian optimization, broad sweeps, automated architecture search or tune on outer scores. TabPFN has no search in this project. The majority baseline has no search. Run all models sequentially for a given fold if GPU memory is limited; parallelize independent folds on CPU only with controlled thread counts.

### 3.3 Preprocessing and predictions

- Use a pipeline; fit scaling, constant-column removal and PCA (when requested) on the training portion of each inner or outer split only. Use `VarianceThreshold(0)` on training data, then `StandardScaler` for logistic regression, SVM and MLP. Trees use unscaled input except when PCA is explicitly requested. TabPFN uses its native preprocessing on non-PCA inputs. No global normalization, feature selection, resampling, batch correction or supervised dimensionality reduction.
- Preserve a fixed class ordering and align every predicted probability column to it. Use probability argmax for top-1 and the two highest scores for top-2. Record the class predictions and all seven probabilities for every held-out specimen. SVM calibration must not mix patient groups (see below).
- No class weighting or oversampling in the primary experiment: class imbalance is modest, and macro-F1 is the tuning objective. No calibration experiment. Probability outputs need not be interpreted as calibrated risks.
- Use deterministic per-fold seeds for stochastic models, fixed versions, and CPU execution by default except TabPFN (GPU if available). Record hardware, versions, seeds and actual runtime. Do not silently omit failed models.

## 4. Model specifications and hyperparameter search

All models solve the same seven-class problem. Grid entries are discrete candidate values, not continuous intervals. Parameters not listed should remain at the installed library defaults, except for fixed settings explicitly specified below. Check library compatibility at setup; record any necessary equivalent parameter names or version-specific changes. Do not expand searches based on test performance.

| Model | Hyperparameters to tune | Fixed configuration | Reference candidate (include in search) |
|---|---|---|---|
| Majority class | None | `DummyClassifier(strategy='prior')` | Same |
| L2 logistic regression | `C`: 0.001, 0.01, 0.1, 1, 10, 100 | multinomial softmax, `solver='lbfgs'`, L2, `max_iter=3000` | C=1 |
| Elastic-net logistic regression | `C`: 0.001, 0.01, 0.1, 1, 10, 100; `l1_ratio`: 0.1, 0.5, 0.9 | multinomial, `solver='saga'`, elastic net, `max_iter=5000`, `tol=1e-3` | C=0.1, l1_ratio=0.5 |
| RBF SVM | `C`: 0.1, 1, 10, 100; `gamma`: 0.1, 1, 10 times `scale` | `SVC(kernel='rbf', probability=False)`; group-aware calibration described below | C=1, gamma=scale |
| Random forest | `max_depth`: None, 5, 10, 20; `min_samples_leaf`: 1, 2, 5, 10; `max_features`: 'sqrt', 0.1, 0.3 | `n_estimators=300`, bootstrap=True, Gini | depth=None, leaf=2, features='sqrt' |
| XGBoost | `max_depth`: 2, 3, 5; `learning_rate`: 0.03, 0.1; `n_estimators`: 100, 300; `min_child_weight`: 1, 5; `reg_lambda`: 1, 10 | `objective='multi:softprob'`, `eval_metric='mlogloss'`, `tree_method='hist'`, subsample=0.8, colsample_bytree=0.8, reg_alpha=0 | depth=3, lr=0.1, trees=100, child=1, lambda=1 |
| CatBoost | `depth`: 3, 4, 6; `learning_rate`: 0.03, 0.1; `iterations`: 100, 300; `l2_leaf_reg`: 1, 3, 10 | `loss_function='MultiClass'`, CPU, verbose=False, allow_writing_files=False | depth=4, lr=0.1, iterations=100, l2=3 |
| MLP | `hidden_layer_sizes`: (32,), (64,), (128,), (64,32); `alpha`: 0.0001, 0.01, 0.1; `learning_rate_init`: 0.0003, 0.001 | sklearn `MLPClassifier`, ReLU, Adam, batch_size=32, max_iter=300, early_stopping=False | (64,), alpha=0.01, lr=0.001 |
| TabPFN | None | Local pretrained `TabPFNClassifier`, one pinned checkpoint/version, default native preprocessing and ensemble configuration | Same |

### Implementation details

- Logistic regression: use the installed sklearn version's equivalent multinomial penalty API; do not switch to one-vs-rest. Report convergence warnings; if needed allow one deterministic retry with twice the iteration limit, recording it.
- SVM: define gamma multiplier relative to `1/(p * Var(X_train_scaled))`, computed within each training fit. For tuning, use SVC decision/predicted classes without calibration. For final probability metrics use sigmoid `CalibratedClassifierCV` with explicit three-fold patient-disjoint splits on the outer training data and `ensemble=False`, wrapping the complete preprocessing + SVC pipeline. Use a group-aware split at every learning-curve size; if infeasible, report probability metrics as unavailable for that cell or use a predeclared decision-score-only evaluation, not ungrouped Platt calibration. Note that tuning uses uncalibrated classification while final predictions use calibrated probabilities.
- MLP: no dropout, custom network, scheduler or early-stopping validation partition. The sklearn model is sufficient. `alpha` is its L2 penalty; no other architecture search. Fixed iteration budget avoids internal sample-level validation leakage.
- XGBoost/CatBoost: no early stopping; number of boosting iterations is explicitly tuned. No GPU-specific tuning. Limit threads (e.g., 2–4 per fit).
- TabPFN: Use TabPFN-3.5. confirm the installed model supports seven classes and the largest feature dimension (2,322), and that local checkpoint access/licensing is available. Pin the version, checkpoint and actual ensemble count before running; do not use an external inference API. If the supported feature limit is smaller, do not silently truncate features or bypass safety limits: mark the raw-input result unavailable and report the explicitly defined PCA results separately. If an out-of-memory error occurs, retry once using documented lower-memory settings without changing model semantics, then report failure. No fine-tuning or checkpoint comparisons.
- Majority baseline uses training class priors; ties use the fixed class ordering.

## 5. Experiment A — Classifier comparison on all features

**Input:** all 2,322 published features. **Goal:** compare model families without changing the feature representation.

Run the protocol in Section 3 for the eight learned classifiers and the majority baseline. Use the same fold assignments and tuning metric. Save per-fold selected hyperparameters, held-out probabilities, predicted classes, true classes, wall-clock fit/tuning and prediction times. Include the published unconditional accuracy reference in the summary table/plot (clearly labeled different protocol).

Outputs: one model comparison table, one top-1/macro-F1 comparison plot, and confusion matrices for all learned classifiers (one matrix per model, averaged or summed across repeats with clearly labeled counts). Do not select a single winner using a test fold and then re-evaluate on that same fold as if independent.

## 6. Experiment B — Three nested feature availability groups

**Goal:** quantify the potential benefit of adding modalities that are progressively harder to recover from FinaleDB fragment coordinates. These are subsets of the already published ARTEMIS matrix, not newly generated data.

| Group | Definition | Included columns | Expected dimension |
|---|---|---|---:|
| B1 | Features that can be reliably extracted from FinaleDB data | `cov_` (473), `ratio_` (473), `zscore_` (39) | 985 |
| B2 | Features that can be reliably extracted or reasonably inferred | B1 + `states_` (420) + histone-mark features (131) | 1,536 |
| B3 | All data | B2 + ARTEMIS repeat k-mer families (786) | 2,322 |

The classification is operational, not a guarantee of exact reproduction. B1 assumes matching genome build, bin definitions, GC correction, mappability masks and reference normalization for chromosome-arm z-scores. B2 assumes external chromatin-state and histone-mark annotations can be used to infer regional fragmentation summaries; it does not imply direct measurement of sample-specific epigenetic marks. Inspect the published feature definitions and flag any feature whose computation cannot be supported by fragment coordinates. Use the above groups as the fixed working partition unless the audit reveals a concrete contradiction; document any change before model fitting. B3 repeat k-mer features depend on sequenced read content and are not reliably reconstructed from deidentified fragment coordinates alone.

Build a feature manifest from the actual CSV column names and the repository's feature mapping, explicitly listing each column, modality, group membership and rationale. Validate expected counts, disjoint primitive groups, and nesting B1 ⊂ B2 ⊂ B3. Do not rely on guessed histone prefixes or treat unidentified columns as repeats without checking annotations.

Run every learned model on B1 and B2 with the same tuning budget and outer splits as A. Reuse A's results for B3 (do not retrain). Reuse the majority baseline throughout. Report absolute metrics and paired differences B2−B1, B3−B2, B3−B1 for each model. Make one grouped model-by-feature-set plot or heatmap. Interpret differences as predictive value of the released feature sets, not causal effects of specific modalities; feature dimension also changes.

## 7. Experiment C — Feature dimension and sample efficiency

Both parts are required. Use B3 (all features) as the primary input for both; do not cross every PCA dimension with every training fraction or feature group. Run all eight learned classifiers; the majority baseline is optional for C1 and should be included in C2. Reuse A wherever conditions match exactly.

### C1. PCA dimensionality

Evaluate `p = [10, 25, 50, 100]` plus the unreduced A baseline. For each fit, remove constant features, standardize, then fit PCA with `whiten=False` and deterministic full SVD on the training partition only. Apply the same PCA transform to validation/test data. For all models use the resulting unwhitened component scores without an additional scaler, so PCA has the same meaning across models. TabPFN may apply its native preprocessing afterward. For RBF SVM calculate gamma on the actual PCA representation.

Use hyperparameters selected in A for the corresponding outer fold, without a fresh search at each p, to keep costs low. These configurations were selected using only that fold's training data. This is a fixed-hyperparameter sensitivity experiment, not a comparison of optimally tuned models at each dimensionality. If a component count exceeds `min(n_train - 1, n_nonconstant_features)`, mark it unavailable rather than silently changing p. Record explained variance ratio (training only). Plot top-1 and macro-F1 versus p with the unreduced baseline indicated separately.

### C2. Learning curves

Evaluate training fractions `[0.25, 0.50, 0.75, 1.00]` of the **outer training patients**, not of the whole dataset. Keep the outer test partition unchanged. For each outer fold, generate deterministic, nested, approximately class-stratified patient subsets by shuffling patient IDs separately within each cancer class and taking the first rounded fraction per class (at least one group per class). Include all specimens of a selected patient. Save subset membership; reuse across every model. Report realized patient and specimen counts. Require all classes in training; do not substitute held-out patients.

To avoid leaking information from the larger training set into small-sample tuning, do **not** reuse A's tuned hyperparameters for reduced fractions. Use the fixed reference candidates in Section 4 for every fraction, including 100%, and the same reference settings throughout. TabPFN uses its pinned default. Refit preprocessing and model from scratch on each subset. The 100% reference curve point is not necessarily the tuned A result; label it accordingly. SVM calibration follows the group-aware rule above and may be infeasible in small subsets; report that explicitly. Do not use PCA in this part except if a model cannot support the raw input, in which case report raw-input unavailable rather than changing the learning-curve definition.

Plot top-1 and macro-F1 against realized training patient count (or fraction with patient counts annotated), with repeat-level variability. This evaluates fixed configurations' sample efficiency rather than best achievable performance after per-size tuning.

## 8. Metrics and aggregation

Primary reporting metrics: top-1 accuracy and macro-F1 (zero_division=0). Secondary: top-2 accuracy, balanced accuracy, macro one-vs-rest AUROC using aligned class probabilities, and runtime. Compute metrics on the concatenated held-out predictions for each complete outer repeat; report mean and standard deviation over five repeats. Also retain fold-level metrics for diagnostics. Do not pool all repeated predictions as independent observations or claim that repeat SD is a confidence interval. Report paired differences using the same repeats and folds, without formal significance testing. Use specimen-level scores for direct comparison to the published reference; if repeated patients exist, additionally report patient-balanced metrics using weights 1/(number of specimens for that patient) or one predeclared patient-level aggregation, clearly labeled. Missing probability outputs should yield NA for affected metrics, not fabricated scores.

## 9. Execution and deliverables

Recommended order: audit and split manifest → smoke test on one outer fold → A → B1/B2 → C1/C2 → report. Do not modify the protocol based on outer test results. Cache completed fits/predictions by experiment, model, feature group, repeat, fold, PCA dimension and fraction, so interrupted runs resume without duplication. Use a single common evaluation module and configuration file; avoid one-off scripts per model. Keep dependencies minimal (numpy, pandas, scikit-learn, xgboost, catboost, tabpfn, matplotlib, plus required TabPFN dependencies).

Deliver:

- README with exact environment/setup and execution commands; pinned dependency versions and a machine-readable configuration.
- Dataset audit, patient mapping, feature manifest, split and learning-curve subset manifests.
- Reusable model factory, preprocessing, evaluation and plotting scripts; deterministic seed handling and basic tests for leakage, class alignment and feature counts.
- CSV results with held-out predictions and probabilities, metrics, selected parameters, runtime, warnings/failures and patient counts. Keep original data separate; do not redistribute unless permitted.
- A concise results report (Markdown or PDF as convenient) containing A comparison, B incremental modality results, both C curves, limitations and a short summary of findings relevant to Phase II.

No additional biological cohorts, deep learning architectures, feature engineering, model ensembles or extensive hyperparameter experiments are required. The largest tuning work is A and B (three feature sets × 25 outer folds × up to 12 configurations × 3 inner folds per tunable model); C deliberately avoids new searches. If runtime is excessive, first reduce parallelism-related overhead, then report a proposed uniform reduction in tuning budget or repeats before changing the protocol. Preserve identical evaluation conditions across models.

## 10. Limitations to acknowledge

The cohort is small and high-dimensional; repeated specimens may reduce effective sample size. Published scores were verified from shipped predictions by the supplied audit, not by independently retraining the original method. The new grouped repeated CV is not identical to the paper's leave-one-out evaluation. Published feature matrices may contain cohort-level preprocessing whose training/test separation cannot be reconstructed from the release; our own transformations must be strictly fold-local. FinaleDB recoverability assignments are informed hypotheses pending Phase II verification. No claim of independent external validation or clinical utility is warranted from Phase I alone.
