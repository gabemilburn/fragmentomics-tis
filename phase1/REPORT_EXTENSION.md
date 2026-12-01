# Phase I extension — report

Follow-up to `REPORT.md` as specified in `phase1_fragmentomics_extension.md` (E1–E6). Cohort, features, outer partitions, inner CV
(3-fold patient-grouped stratified, macro-F1 objective, first-candidate tie breaking) and seeds are unchanged from Phase I. All
outputs are in `outputs/extension/`; Phase I outputs were not modified. Numbers are concatenated-OOF metrics per repeat, mean ± SD
over the 5 repeats (%), unless labelled LOO. Full tables: `outputs/extension/results/tables/*.md` (CSV alongside in `results/`).

**Headline.** Kernel methods give a small B1 gain over L2 logistic regression (+1–1.5 points top-1), PCA does not help B1, and
TabPFN remains the strongest B1 model in both repeated CV (67.1%) and LOOCV (68.6% top-1 vs the published DELFI-only 62.8%). On all
features nothing clearly beats L2 logistic regression; differences among the top B3 models are within resampling noise.

## E1 — Expanded SVM search

30-point RBF grid (C 0.1–10⁴ × γ-multiplier 0.001–10) and a linear SVM (6 C values), Platt calibration as before.

| | B1 | B2 | B3 |
|---|---|---|---|
| RBF SVM, original grid | 59.5 ± 0.9 | 61.4 ± 1.1 | 64.5 ± 1.5 |
| RBF SVM, expanded | 58.8 ± 1.3 | 60.8 ± 1.5 | 64.9 ± 1.6 |
| Linear SVM | 58.6 ± 1.2 | 61.5 ± 2.3 | 64.9 ± 1.6 |
| L2 logistic (reference) | 62.6 ± 1.8 | 63.5 ± 1.4 | 68.3 ± 1.6 |

Widening the grid removes the original corner solution (C = 100 / γ 0.1 in 88–100% of folds) but does not improve accuracy: the
inner macro-F1 surface is flat, with ties in 72–84% of folds (expanded RBF) and in every fold for the linear SVM (all six C values
tie, consistent with separable training data). SVMs remain 3.5–4 points below L2 logistic regression. The SVM deficit is therefore not a
grid artefact.

## E2 — Kernel ridge and kernel logistic regression

Linear, Gaussian and Laplacian kernels on standardized features, plus a per-family inner-CV-selected kernel (`*_auto`).
Top-1 / macro-F1:

| | B1 | B2 | B3 |
|---|---|---|---|
| KRR linear | 61.5 / 61.5 | 63.8 / 64.1 | 68.8 / 67.4 |
| KRR Gaussian | 63.3 / 63.0 | **65.7 / 65.4** | **68.8 / 68.0** |
| KRR Laplacian | 64.0 / 63.7 | 63.6 / 63.3 | 67.7 / 66.7 |
| KRR inner-selected | 63.3 / 62.9 | 64.4 / 64.3 | 68.6 / 67.6 |
| KLR linear | 63.1 / 63.0 | 64.4 / 64.1 | 68.7 / 67.7 |
| KLR Gaussian | 63.9 / 63.4 | 64.7 / 64.2 | 68.0 / 67.0 |
| KLR Laplacian | 62.9 / 62.8 | 61.4 / 61.0 | 65.6 / 64.2 |
| KLR inner-selected | **64.1 / 63.7** | 63.2 / 62.7 | 68.1 / 67.1 |
| L2 logistic | 62.6 / 62.1 | 63.5 / 62.6 | 68.3 / 67.1 |

- All kernel models beat the SVMs by 2–6 points. Against L2 logistic regression the gains are +0.5–1.5 top-1 on B1/B2 and ≤ +0.5
  on B3 (paired repeat SD 1–2 points). Bootstrap for KRR Gaussian − L2 on B3: +0.4 [−1.9, 2.7] top-1.
- Linear vs nonlinear: on B3 the linear kernels match the Gaussian ones; nonlinearity helps slightly only on the smaller B1/B2.
  Inner-selected variants pick the Gaussian kernel most often (KLR B1: rbf 15, linear 8, Laplacian 2 of 25 folds).
- Squared vs cross-entropy loss: similar accuracy, but KLR gives usable probabilities (log loss 0.94–0.97 on B3 vs 1.06 for L2).
- Nonlinear and inner-selected KLR select the smallest λ (10⁻⁵) in 64–100% of folds and KRR Laplacian λ is at its minimum in 72–84%; the optimum may lie
  beyond the grid. Per the spec no further search was run.
- 0 Laplacian bandwidth failures, 0 KLR convergence retries, no negative-eigenvalue flags.

Figure: `outputs/extension/figures/E1E2_kernel_models.png`.

![E1/E2](outputs/extension/figures/E1E2_kernel_models.png)

## E3 — TabPFN and PCA

| Representation | L2 B1 | TabPFN B1 | L2 B3 (C retuned) | TabPFN B3 |
|---|---|---|---|---|
| Unreduced | 62.6 | 67.1 | 68.3 | 66.6 |
| PCA 10 | 55.3 | 57.0 | 60.5 | 63.7 (C1) |
| PCA 25 | 59.5 | 62.2 | 65.0 | 68.1 (C1) |
| PCA 50 | 59.9 | 62.2 | 64.8 | 69.1 (C1) |
| PCA 60 (B1 control) | 61.5 | 63.4 | — | — |
| PCA 100 | 62.9 | 61.4 | 66.7 | 69.0 (C1) |
| PCA 125 (B3 control) | — | — | unavailable* | **69.3** |
| Modality-wise PCA (60 / 125) | 59.6 | 66.6 | 65.2 | 69.0 |

\*125 components exceed the smallest inner training set (119 patients); reported as unavailable, not reduced (25 tasks, the only
failures in the extension).

- **B1: PCA never helps.** TabPFN B1 loses 4–10 points with ordinary PCA. Modality-wise PCA (cov 25, ratio 25, z-score 10) recovers
  almost the whole gap (66.6 vs 67.1), 3.2 points above the matched ordinary PCA-60 control.
- **B3: TabPFN gains 2.4–2.7 points from any 50–125 component representation** (ordinary or modality-wise), reaching the L2
  level. L2 logistic regression retuned on PCA is always below its unreduced result (retuning C gains 4.6 points over the fixed-C C1 run
  at PCA-25, ≤ 1 point elsewhere).
- Explained variance (training folds): B1 PCA-60 88%, B3 PCA-125 96%. Modality-wise PCA keeps 70% (ratio) to 93% (z-score) per
  modality (`E3_explained_variance`).

![E3](outputs/extension/figures/E3_pca.png)

## E4 — Leave-one-out evaluation

The patient map matches the audit (226 distinct patients), so LOOCV leaves out one specimen. The shortlist was chosen once, from
repeated-CV macro-F1, and saved before LOOCV (`outputs/extension/manifests/E4_shortlist.json`). Inner 3-fold CV is rerun in every
225-patient training set (seed 20000 + index). Metrics are computed on the 226 concatenated predictions.

| Model | Features | Top-1 | Top-2 | Macro-F1 | AUROC | Repeated-CV top-1 |
|---|---|---|---|---|---|---|
| L2 logistic | B1 | 62.8 | 81.4 | 61.8 | 88.3 | 62.6 |
| KLR inner-selected | B1 | 63.7 | 81.4 | 63.1 | 90.2 | 64.1 |
| RBF SVM expanded | B1 | 60.6 | 79.2 | 59.6 | 84.1 | 58.8 |
| **TabPFN** | **B1** | **68.6** | **81.4** | **68.0** | 90.6 | 67.1 |
| L2 logistic | B3 | 69.0 | 84.1 | 67.8 | 91.8 | 68.3 |
| Elastic net | B3 | 69.5 | 83.6 | 68.1 | 92.5 | 68.4 |
| KRR Gaussian | B3 | 68.1 | 81.9 | 66.8 | 90.5 | 68.8 |
| RBF SVM expanded | B3 | 66.8 | 81.0 | 65.5 | 87.5 | 64.9 |
| MLP | B3 | **72.1** | 83.6 | **71.2** | 92.5 | 67.5 |
| TabPFN | B3 | 67.7 | 84.5 | 66.5 | 91.8 | 66.6 |
| TabPFN | B3 PCA-125 | 65.5 | 84.5 | 64.8 | 92.2 | 69.3 |
| *Published ARTEMIS–DELFI* | all | *65.9* | *80.1* | | | |
| *Published DELFI-only* | DELFI | *62.8* | *78.3* | | | |

- **Feature-matched comparison (B1 vs published DELFI-only 62.8 / 78.3):** L2 B1 reproduces the published top-1 exactly (62.8) with
  higher top-2 (81.4). TabPFN B1 reaches 68.6 / 81.4, +5.8 top-1 over the published DELFI-only model and above the published
  ARTEMIS–DELFI ensemble (65.9 / 80.1), using DELFI features only.
- With all features, L2, elastic net, KRR, TabPFN and MLP land at 67.7–72.1%. MLP is the best LOO model but was mid-pack in repeated
  CV. Conversely, TabPFN B3 PCA-125 was the best CV model and is among the weakest B3 models in LOO. A single 226-sample LOO run has a
  binomial SE of about 3 points, so these rank reversals are noise-sized. Only results that agree across both protocols (TabPFN B1
  over L2 B1; B3 ≈ 68–69% for linear models) should be trusted.
- Caveats: the shortlist was selected using these same patients, so LOOCV is not independent validation. The published inner
  tuning differs, so this is a closer but not exact replication.

## E5 — Disagreement and fixed ensembles

Equal-weight probability averages, with no tuning. LOO rows reuse the E4 predictions without refitting.

| | Disagreement (CV / LOO) | Ensemble top-1 CV | Ensemble top-1 LOO | Best constituent CV / LOO |
|---|---|---|---|---|
| L2 B1 + TabPFN B1 | 25.0% / 25.7% | 64.5 ± 2.9 | 66.4 | TabPFN 67.1 / 68.6 |
| L2 B3 + TabPFN B3 | 16.1% / 15.0% | 68.1 ± 2.6 | 69.0 | L2 68.3 / 69.0 |
| L2 B3 + TabPFN B1 | 27.1% / 26.1% | 68.9 ± 1.3 | 71.2 | L2 68.3 / 69.0 |

On B1 the two models disagree on a quarter of patients. TabPFN is the uniquely correct model about twice as often as L2 (11.3% vs
6.8% of patients), so averaging *dilutes* TabPFN: the ensemble is below TabPFN B1 (−2.6 [−5.7, 0.4] top-1, bootstrap). Averaging
helps calibration rather than accuracy: L2 B3 + TabPFN B3 has the lowest CV log loss (0.921). The cross-representation L2 B3 +
TabPFN B1 ensemble is nominally best (68.9 CV / 71.2 LOO), but its bootstrap gain over L2 B3 is +0.6 [−1.3, 2.5].

## E6 — Diagnostics

**Tuning boundaries and ties** (`E6_boundary_ties`, `E6_tuning.png`): L2 and elastic-net choices are interior in ≥ 64% of folds.
The original SVM grid hit its corner in 88–100% of folds; the expanded grid has C or γ at an edge in 16–28% of folds. Selection is dominated by ties. KLR λ and KRR Laplacian λ sit at the lower grid edge in most folds (see E2).

![Tuning](outputs/extension/figures/E6_tuning.png)

**Coefficient norms** (refitted selected L2 models, standardized coordinates, mean over 25 folds; `E6_coef_norms`): per √feature on
B3, ratio 0.056 > repeat 0.049 > histone 0.044 > states 0.042 > coverage 0.036 > z-score 0.025. Every modality carries weight, and
the fragment-ratio profile is the most heavily used. These are descriptive, not causal, importances.

**Log loss / Brier** (lower is better; `E6_logloss_brier`). These are calibration figures, so read them alongside top-1:

| Model | B1 log loss / Brier | B3 log loss / Brier |
|---|---|---|
| L2 logistic | 1.444 / 0.550 | 1.062 / 0.461 |
| Elastic net | 1.119 / 0.501 | 0.944 / 0.444 |
| TabPFN | 1.065 / 0.500 | 0.994 / 0.476 |
| KLR Gaussian | 1.102 / 0.507 | 0.944 / 0.449 |
| TabPFN modality-wise PCA | 1.027 / 0.481 | 0.934 / 0.438 |
| L2 B3 + TabPFN B3 ensemble | — | 0.921 / 0.438 |

L2 on B1/B2 is badly overconfident (log loss 1.44). TabPFN and KLR give the best calibrated B1 probabilities.

**Accuracy by stage** (repeated CV, descriptive; `E6_stage_accuracy`). Group sizes: stage 0 n = 2, I 40, II 109, III 33, IV 22,
X 1. The 19 lung-monitoring specimens have no stage and are kept as "unknown". B1 models do best on stage I (74–79%) and
degrade through stage III; B3 models are flatter across I–IV (64–77%). Lung-monitoring specimens are worst (40–55%) for every model. TabPFN B1 is notably better than L2 B1 on stage IV (70% vs 50%, n = 22).

**Bootstrap** (2,000 patient-level paired resamples, seed 42, percentile 95% intervals, conditional on the saved predictions — not
retraining or model-selection uncertainty; `E6_bootstrap`):

| Contrast | Δ top-1 | Δ macro-F1 |
|---|---|---|
| TabPFN B1 − L2 B1 | +4.5 [0.8, 8.2] | +4.7 [0.8, 8.4] |
| TabPFN B3 − L2 B3 | −1.7 [−4.7, 1.1] | −2.0 [−5.3, 0.9] |
| KRR Gaussian B3 − L2 B3 | +0.4 [−1.9, 2.7] | +0.9 [−1.7, 3.5] |
| [L2 B1 + TabPFN B1] − L2 B1 / − TabPFN B1 | +1.9 [0.4, 3.6] / −2.6 [−5.7, 0.4] | +1.9 / −2.8 |
| [L2 B3 + TabPFN B3] − L2 B3 / − TabPFN B3 | −0.2 [−1.5, 1.2] / +1.5 [−0.6, 3.8] | −0.4 / +1.7 |
| [L2 B3 + TabPFN B1] − L2 B3 / − TabPFN B1 | +0.6 [−1.3, 2.5] / +1.9 [−1.3, 5.3] | +0.7 / +1.1 |

TabPFN over L2 on B1 is the only model contrast whose interval excludes zero.

## Runtime and failures

The E1–E3 CPU tasks (1,050) took 123 s on 18 workers, and the 200 TabPFN E3 tasks took 227 s on the H100. E4 ran 2,486 tasks: 1,808
on CPU in 76 min and 678 TabPFN tasks on GPU in 40 min. The elastic net (176 s tuning) and MLP (151 s) dominate. Failures:
only the 25 infeasible L2 B3 PCA-125 tasks. Warnings: MLP `max_iter=300` convergence warnings (3–4 per task, as in Phase I); none
elsewhere (`results/tables/runtimes.md`, `failures.md`). Selected configurations per task are in `results/tasks.csv` (`params`,
`inner_mean_macro_f1`). Per-patient OOF/LOO probabilities, including ensembles, are in `results/per_patient_oof.csv.gz`.

## Conclusion for Phase II

1. **B1-compatible primary model: TabPFN on unreduced B1.** It is best on B1 under both protocols, and the bootstrap gain over L2
   (+4.5 [0.8, 8.2]) is the most robust effect here. Its LOO 68.6% exceeds the published DELFI-only (62.8%) and ARTEMIS–DELFI (65.9%)
   scores. Do not apply ordinary PCA to B1. If dimension reduction is needed, use the modality-wise allocation, which is nearly
   lossless.
2. **B1 secondary/baseline:** keep L2 logistic regression as the reproducible baseline (LOO 62.8%, matching the published
   DELFI-only result), but expect poor calibration. Add **KLR (inner-selected or Gaussian)**, which is +1–1.5 points over L2 with
   much better probabilities and costs seconds per fit. Its λ grid should be extended downwards before Phase II, since λ sat at
   the grid edge.
3. **All-feature (B3) reference:** L2 logistic / elastic net (68–69.5% LOO). Kernel models, TabPFN on 50–125 PCs and MLP are
   statistically indistinguishable from it. Elastic net and TabPFN-PCA give the best-calibrated probabilities.
4. **Drop:** SVMs, in any kernel or grid. Fixed L2 + TabPFN ensembles on B1 also go, because they dilute TabPFN.
5. All of this is exploratory on one 226-patient cohort. The model shortlist and the LOO comparison reuse the same patients, so
   external validity remains untested.
