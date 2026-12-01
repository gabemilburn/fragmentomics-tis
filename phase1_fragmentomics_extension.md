# Phase I extension — ARTEMIS–DELFI classifier benchmark

## Scope and protocol

This is a lightweight follow-up to `phase1_fragmentomics_experiment_overview.md` and `REPORT.md`, not a replacement. Reuse the existing code, feature manifest, data and predictions. Do not expand the dataset, tune tree ensembles again, introduce learned modality weights, fine-tune TabPFN or begin Phase II.

The audited cohort contains 226 distinct patients, seven cancer classes and 2,322 features. B1 = 985 DELFI features; B2 = B1 plus 551 chromatin/histone features; B3 = all 2,322 features. Existing reference results include L2 logistic regression at 68.3% on B3, TabPFN at 67.1% on B1 and 69.1% on B3 with 50 PCs. RBF SVM selected the edge of the original tuning grid in 22/25 B3 folds.

For E1–E3, reuse the **exact saved 25 outer partitions** (five repetitions of patient-grouped stratified five-fold CV). Use the existing three-fold patient-grouped stratified inner CV, macro-F1 tuning objective, seeds and deterministic tie breaking. The explicit expanded grids below supersede the original 12-candidate cap for the new kernel models only. Fit every scaler, feature filter, PCA, kernel bandwidth and calibration transformation within its training partition, including inner folds. No class weighting, oversampling or new feature selection. Keep TabPFN's original checkpoint and inference settings. Report concatenated out-of-fold (OOF) metrics per repeat, mean ± SD, and paired differences versus the original results.

## E1 — Expanded SVM search

Run on B1, B2 and B3. Use the original standardized-input SVC and group-aware sigmoid calibration protocol.

- RBF SVM: full Cartesian grid `C = [0.1, 1, 10, 100, 1000, 10000]`, `gamma_multiplier = [0.001, 0.01, 0.1, 1, 10]` (30 candidates). Compute `gamma = multiplier / (p * Var(X_train_scaled))` within each fit.
- Linear SVM: `SVC(kernel='linear', probability=False)` with the same six C values. Keep the same calibration protocol.
- Tune using uncalibrated predicted classes, then calibrate the selected model on the outer training data using the original explicit three-fold patient-disjoint calibration splits. Never calibrate on outer test labels.
- Record selected parameters and boundary-hit frequencies. Do not automatically expand the search further. Compare against the original RBF SVM and L2 logistic regression on matched splits.

## E2 — Kernel regression

Run kernel ridge regression (KRR) and multinomial kernel logistic regression (KLR) on B1, B2 and B3. Use training-only variance filtering and feature standardization. Gaussian and RBF refer to the same kernel; do not run duplicate variants.

### Kernels

For standardized inputs x and z, with p retained features:

| Kernel | Definition | Bandwidth grid |
|---|---|---|
| Linear | `k(x,z) = x.T @ z / p` | None |
| Gaussian (RBF) | `k(x,z) = exp(-gamma * ||x-z||_2^2)` | gamma multiplier `[0.001, 0.01, 0.1, 1, 10]` times the E1 gamma scale |
| Laplacian | `k(x,z) = exp(-gamma * ||x-z||_1)` | gamma multiplier `[0.001, 0.01, 0.1, 1, 10]` divided by the median positive pairwise L1 distance among training samples |

Use the training-derived bandwidth unchanged for validation/test kernels. If the Laplacian median is undefined, report the condition as failed; do not silently substitute another kernel. Cache Gram matrices and decompositions within each training partition across regularization candidates.

### Kernel ridge regression

Encode labels as seven-column one-hot targets Y. Solve `(K + lambda I) A = Y` using a stable linear solver, not an explicit inverse. Predict scores `K_test @ A` and take the argmax. Use the stated uncentered kernel/no-intercept formulation consistently.

- `lambda = [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]`.
- Evaluate the full grid per kernel (7 linear candidates, 35 each for Gaussian and Laplacian).
- Tune by macro-F1. Compute top-1, top-2, balanced accuracy, macro-F1 and macro one-vs-rest AUROC using raw class scores. These scores are not probabilities: leave log loss and Brier score unavailable and exclude KRR from probability ensembles. Do not add calibration experiments.

### Kernel logistic regression

Use multinomial softmax cross-entropy plus RKHS regularization, with an unpenalized intercept. Implement using an exact training-kernel feature map and the existing L2 logistic regression implementation:

1. Symmetrize the training Gram matrix and eigendecompose `K = U diag(d) U.T`.
2. Retain eigenvalues greater than `1e-10 * max(d)`; flag materially negative eigenvalues rather than hiding them.
3. Train on `Z = U diag(sqrt(d))` and transform validation/test samples via `Z_test = K_test @ U @ diag(1/sqrt(d))`. Do not fit the eigendecomposition on validation or test samples, and do not rescale Z afterward.
4. Fit multinomial logistic regression with L2 penalty, intercept, L-BFGS and `max_iter=1000`. For objective `mean cross_entropy + lambda/2 * ||W||_F^2`, use scikit-learn `C = 1/(n_train * lambda)` under its usual unweighted sum-loss convention; verify the installed implementation's convention.

- `lambda = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10]`.
- Full grid per kernel as above. Report convergence failures; retry once with a higher iteration limit if necessary and log it.
- Save aligned class probabilities and the usual metrics.

Treat each kernel as a separately reported model variant. Also evaluate an inner-CV-selected kernel variant per regression family by choosing among all its candidates using only the inner scores. This avoids picking the kernel from outer test outcomes when reporting a within-fold selected model. Compare linear vs nonlinear kernels, squared loss vs cross-entropy, and against E1 SVM and original logistic regression. Do not add polynomial kernels or other model families.

## E3 — TabPFN and PCA

Only use L2 logistic regression and the pinned TabPFN model. All PCA uses training-only standardization and unwhitened components, as in the original plan. Retune L2 regularization independently for every representation with its original C grid; do not reuse the unreduced configuration. Keep TabPFN fixed.

### E3a: B1 PCA

Test 10, 25, 50 and 100 PCs, plus the existing unreduced B1 reference. Compare to existing B3 PCA results; note that original B3 L2 PCA results did not retune C. For a matched comparison, retune B3 L2 on those same four PCA dimensions (reuse existing TabPFN results).

### E3b: Modality-wise PCA

Fit separate PCA transforms for each modality, concatenate their scores, and do not whiten or apply another external scaler. Use the following fixed allocation (no dimension search):

| Modality | PCs |
|---|---:|
| Coverage | 25 |
| Fragment-size ratios | 25 |
| Chromosome-arm z-scores | 10 |
| Chromatin states | 25 |
| Histone marks | 15 |
| Repeat k-mers | 25 |

Evaluate B1 (60 PCs) and B3 (125 PCs). Report ordinary PCA at matching total dimensions (60 and 125) as controls, using the same two classifiers and tuning rules. Do not silently reduce an infeasible component count. Record per-modality explained variance and compare against raw inputs. No learned modality weighting.

## E4 — Leave-one-out evaluation

After E1–E3, run LOOCV on the following compact shortlist. The audit confirms all 226 samples are distinct patients; verify that the input IDs still match the audit. If repeated patients appear, leave out entire patient groups instead and document the changed protocol.

| Model | Representations |
|---|---|
| L2 logistic regression | B1, B3 |
| Elastic net | B3 |
| Best SVM from E1 | B1, B3 |
| Best kernel regression variant from E2 | B1, B3 |
| TabPFN | B1, B3, one PCA representation selected from E3 (or original C1) |
| MLP | B3 |

Select the SVM/kernel shortlist and PCA representation once using mean repeated-CV macro-F1, with top-1 as tie breaker; save the selection before LOOCV. For tunable models rerun three-fold grouped stratified inner CV inside each 225-patient training set using the relevant grid. Use a deterministic seed such as `20000 + loo_index` for the inner splits. Never reuse hyperparameters selected using the held-out patient. Fit all preprocessing anew. If LOOCV is expensive, parallelize CPU folds and cache predictions rather than changing tuning silently.

Compute metrics on all 226 concatenated held-out predictions, not separately on singleton folds. Compare top-1/top-2 with the published unconditional LOO scores: ARTEMIS–DELFI 65.9%/80.1%, DELFI-only 62.8%/78.3%. B1 is the appropriate feature-matched DELFI reference. The paper's original inner tuning differs; this is a closer but not exact replication. The shortlist is exploratory because these same patients informed its selection; LOOCV is not independent validation.

## E5 — Prediction disagreement and simple ensembles

Use existing saved OOF probabilities; no new fitting required. Align patient IDs, repeat, fold, labels and class-column order. For L2 and TabPFN, calculate disagreement rate, both correct, both wrong, only L2 correct and only TabPFN correct. Compute these within each repeat and summarize across repeats.

Evaluate three fixed equal-weight probability averages:

- L2 B1 + TabPFN B1.
- L2 B3 + TabPFN B3.
- L2 B3 + TabPFN B1.

Use probability argmax and the usual metrics, with paired differences against each constituent on the same repeats. No tuned weights, stacking, or averaging across incompatible splits. Optionally compute these same fixed combinations from E4 LOO predictions once available, without refitting. These are exploratory ensembles, not independently validated improvements.

## E6 — Diagnostics from existing and new results

- Plot selected L2 C values, elastic-net C and L1 ratios, and new kernel/SVM parameter frequencies. Note boundary selections and ties.
- For standardized L2 and elastic-net models, report per-modality coefficient Frobenius norms and norms divided by sqrt(feature count), using fold-specific fitted coefficients in standardized coordinates. Summarize across folds; if coefficients were not saved, refit the existing selected models only. Do not interpret coefficients as causal feature importance or infer true biological sparsity from the L1 ratio alone.
- Report descriptive accuracy by cancer stage for leading models using verified metadata joins; retain unknown stage separately or report excluded counts. Do not assume the added lung specimens have stage labels. Include subgroup sizes; no subgroup significance tests.
- Compute multiclass log loss and Brier score (`mean(sum((p - onehot(y))**2, axis=1))`) for models with valid probabilities, including fixed ensembles. Keep the original metric convention and fixed class order; no calibration tuning.
- For selected paired contrasts (L2 vs TabPFN on B1 and B3, best kernel vs L2 on B3, ensemble vs constituents), use 2,000 patient-level paired bootstrap resamples, seed 42. Draw patient IDs jointly for both models and retain all repeats of each sampled patient; compute each repeat's metric difference then average across repeats. Use percentile intervals, clearly labeled as conditional on saved predictions, not full retraining/model-selection uncertainty. Repeat SD is not a confidence interval.

## Outputs and stopping rule

Run E1/E2 and E3 in parallel where practical, and E5/E6 diagnostics using available predictions while new models run. E4 follows the shortlist decision. Reuse the original result format, save new outputs in a separate extension directory and do not overwrite Phase I results. Produce a concise `REPORT_EXTENSION.md`, model/feature comparison tables, PCA plots, tuning diagnostics, ensemble/disagreement table, LOO comparison table, per-patient OOF scores, selected configurations, runtimes and failure log. Include a short conclusion about which models and representations to carry into Phase II, especially B1-compatible ones.

Do not rerun the original tree models, learning curves or other completed cells unless needed to recover a missing diagnostic. No additional search rounds without explicit approval. Stop after these experiments; improvements are exploratory and the single cohort cannot establish external validity.
