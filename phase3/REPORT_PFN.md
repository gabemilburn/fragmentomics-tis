# Phase III report: a specialized nanoTabPFN for ARTEMIS tissue of origin

Spec: `../nanoTabPFN-plan.md`. Code and reproduction: `README.md`. Timeline: `LOG.md`. Priors: `PRIORS.md`.
All runs: `LEADERBOARD.md`, `outputs/dev_results.csv`, `outputs/full_results.csv`, `outputs/runs/*.json`.

## Summary

| Model (B3, 7-class TOO) | Repeated-CV top-1 (25 saved folds) | Macro-F1 | Top-2 | Bal. acc. | AUROC | Log loss |
|---|---|---|---|---|---|---|
| Generic-prior PFN (A2, 100k tasks) | 51.9 ± 1.3 | 49.4 | 73.0 | 49.3 | 84.4 | 1.375 |
| **Specialized PFN, latent prior (100k tasks)** | **68.8 ± 1.6** | 67.5 | 83.2 | 68.1 | 92.0 | 0.955 |
| Specialized PFN, latent prior (500k), healthy-referenced PCA | 68.8 ± 1.5 | 68.5 | 83.2 | 69.4 | 92.1 | 0.951 |
| Same recipe, second pretraining seed (robustness check, after freezing) | 68.7 ± 1.4 | 68.5 | 82.4 | 69.1 | 92.1 | 0.945 |
| Specialized PFN, focused latent prior (200k) | 68.5 ± 2.1 | 67.9 | 83.9 | 68.8 | 91.6 | 0.988 |
| **Ensemble of 5 specialized PFNs** | **69.4 ± 1.3** | 69.2 | 83.6 | 69.8 | 92.0 | 0.948 |
| **5 PFNs + L2 logistic regression** | **70.5 ± 1.3** | 70.1 | 84.7 | 70.6 | 92.4 | 0.914 |
| Phase I L2 logistic regression | 68.3 ± 1.6 | 67.1 | 83.5 | 66.8 | 91.9 | 1.061 |
| Phase I TabPFN-3.5, PCA-125 | 69.3 ± 1.6 | 68.9 | 83.9 | 68.5 | 91.6 | 0.945 |

Mean ± SD over the 5 repeats, metrics on each repeat's pooled held-out predictions (Phase I convention). Phase I rows
are recomputed by this code from Phase I's saved predictions and match its reports exactly.

- **The 75% target was not reached.** The best result is 70.5%, and that comes from an ensemble that includes logistic
  regression. The best custom PFN on its own reaches 68.8%; an ensemble of PFNs reaches 69.4%.
- **Specialization matters a lot, but only against the generic prior.** At the same 100k-task budget, the latent-factor prior
  beats the generic SCM prior by +16.9 pp (paired bootstrap 95% CI [12.8, 21.1]).
- **Against strong baselines the PFN only ties.** A 0.83M-parameter model trained for 5 GPU-minutes matches Phase I's tuned
  L2 logistic regression (+0.4 pp, CI [−2.4, 3.5]) and TabPFN-3.5 on PCA-125 (−0.5, [−3.5, 2.4]). No PFN or ensemble
  separates from either baseline: the best, PFNs + LR, is +2.2 [−1.0, 5.7] vs LR and +1.2 [−1.4, 3.8] vs TabPFN.
- On the development protocol, every reasonable prior, representation and architecture lands at 66–69% inner accuracy.
  That band is the same width as the protocol's noise and seed variance (below). The ceiling looks like the information
  in 120–180 labelled specimens, not model capacity or pretraining compute: 5× more pretraining gave ≤ +1 pp, while
  synthetic loss kept falling.

## 1. Setup

**Data.** The published ARTEMIS–DELFI TOO matrix (226 patients, 7 classes: Breast 54, Cholangiocarcinoma 25,
Colorectal 27, Gastric 27, Lung 31, Ovarian 28, Pancreatic 34; B3 = 2,322 features), loaded through Phase I.

**Protocols.**
- *Development (selection):* repeat 0 of the saved partitions. Inside each of its five outer training sets, the Phase I
  3-fold patient-grouped inner splits give 15 inner validations (≈120 training / 60 validation specimens). **Every
  selection (priors, checkpoints, representations, ensembles, finalists) used only the inner score.** The repeat-0
  outer score was logged but not used.
- *Full:* the 25 saved outer partitions (5 × 5-fold), run once per finalist after the finalists were frozen in
  `runs.FINAL` (03:20 UTC).
- *LOOCV:* optional, run for three finalists (section 7).

**Leakage controls.**
- No prior uses ARTEMIS TOO specimens or labels, so every checkpoint is pretrained once and reused across folds.
- Standardization and PCA are fitted on the labelled (context) rows of each partition only. That holds for real folds and
  for synthetic tasks, which pass through the same `prep.represent`.
- The *reference pool* is 1,276 specimens from the other ARTEMIS-repository cohorts with the same 2,322 features:
  Cristiano detection-cohort healthy (215), LUCAS train/test (853), liver-risk cohort (208). None is a TOO specimen or a
  TOO patient (asserted in `data.reference`). It is used for backgrounds, covariance, the healthy scaling, and (prior
  `canc`) its own cancer/healthy flag. Plan section 8 allows independent reference samples.
- The fold-local fine-tuning experiment (section 5) used only the partition's training rows.

## 2. Architecture (A1, section 7)

- **A1 (pretrained nanoTabPFN):** not applicable. nanoTabPFN ships no checkpoint, only a 150-row × 5-feature binary
  prior dump, and TFM-Playground has no downloadable nanoTabPFN checkpoint. Nothing supports 7 classes and 25–125+
  features, so nothing was evaluated outside its supported range.
- **Model (`p3/model.py`):** nanoTabPFN's cell-token design. There is one token per table cell, attention alternates
  between features within a row and rows within a column, query rows attend only to labelled rows, and an MLP decoder
  reads the target-column token. 4 layers, width 128, 4 heads, MLP 256: **0.83M parameters**. Changes from nanoTabPFN:
  - a class embedding with an "unlabelled" index (up to 10 classes),
  - pre-LN blocks with fused SDPA,
  - optional per-column normalization.
  Predictions average 32 random class relabelings.
- **Inputs:** train-local standardize → PCA-k, with scores divided by the leading component's SD so relative PC variances
  are kept. The *healthy-referenced* variant (`hpca<k>`) z-scores features against the independent healthy reference
  specimens (n = 984), then centres on the training rows before PCA. Unreduced B3 (2,322 columns) was never in the
  pretraining distribution (k ≤ 125), so it was not evaluated.

| Variant (latent prior, 100k tasks unless noted) | Dev inner | Note |
|---|---|---|
| Cell tokens, column norm (default) | 66.3 | |
| No column norm | 66.8 | relative PC scales enter directly |
| Column norm + log-scale embedding | 66.3 | |
| Row (patient) tokens, 6 layers × 256, 3.5M params, 300k tasks | 57.7 | loses per-feature weight sharing |
| Width 192 × 6 layers (2.5M) | stopped | 5× longer training of the default gave ≤ +1 pp, so capacity was not the bottleneck |

The cell-token design is clearly better than patient-level tokens. The column-scale variants are within noise.

## 3. Experiment A: generic prior and feature representations

**A2: generic prior.** The nanoTabICL structural-causal-model prior (TFM-Playground) was dumped once: 1,600 shards × 64
tasks, 264 rows, 16–200 numerical features, 3–7 classes. Trained with the same model and budget, it reaches 50.6% dev
inner and **51.9% full CV**. Mixing generic tasks into the latent prior hurts: a 20% mixture gives 64.6 and a
generic → latent curriculum 63.0, vs 66.3 for latent alone.

**A3: representations** (dev inner, `s_latent`@100k / `l_latent`@500k):

| Representation | s_latent | l_latent |
|---|---|---|
| B3 PCA-25 / 50 / 100 / 125 | 63.6 / 64.0 / 65.8 / 65.2 | — / 66.2 / 66.6 / 67.5 |
| B3 healthy-referenced PCA-50 / 100 / 125 | 66.6 / 66.2 / 64.8 | 67.2 / 68.7 / 68.4 |
| B3 modality-wise PCA (Phase I allocation, 125 dims) | 63.7 | — |
| B1 PCA-50 / B1 modality-wise PCA | 60.8 / 59.6 | — |

- PCA-100/125 is best, matching Phase I's TabPFN finding.
- Healthy-referenced scaling looked like +1 to +2 pp on dev for every prior (`outputs/figures/representation.png`). **It
  did not reproduce on the full protocol** (68.8 vs 68.8). It only shifted errors: balanced accuracy 69.4 vs 68.1, Lung
  recall 51 vs 41, Breast recall 67 vs 79. Treat the dev gain as selection noise.
- B1 alone is clearly weaker, as in Phase I.

**Reference: TabPFN-3.5 on the development protocol** (Phase I pipeline and settings):

| Representation | Dev inner | Outer-0 |
|---|---|---|
| PCA-50 | 64.4 | 69.5 |
| PCA-125 (k ≤ n − 1) | 62.7 | 69.0 |
| B1 unreduced | 61.0 | — |

TabPFN gains more than our PFN from going from ≈120 to ≈180 training specimens. Our B1 run gave 64.1% full CV vs
Phase I's 67.1%. Same partitions and pipeline, 88% identical predictions, different seed: TabPFN's per-estimator feature
subsampling of B1's 985 features makes it seed-sensitive.

## 4. Experiment B: priors

All priors run batched on the GPU (32 tasks × 264 rows × ≤ 2,322 raw features in ~12 ms). Mechanisms, randomization
and data use are in `PRIORS.md`. Effect sizes were calibrated with a logistic-regression probe on the 50-PC
representation: probe accuracy spans ~0.25–0.9 across tasks, against ~0.65 on ARTEMIS.

| Prior (run) | Plan item | Uses real data | Dev inner (best ckpt × rep) | Full CV |
|---|---|---|---|---|
| generic SCM (`s_generic`) | A2 | — | 50.6 | 51.9 |
| latent factors, class-conditional (`s_latent`) | B1/B3 | — | 66.8 | 68.8 (pca100) |
| latent factors, discriminative labels (`s_latent_disc`) | B1 | — | 59.3 | |
| empirical reference covariance (`s_emp`) | B2 | reference pool | 62.4 | |
| real reference backgrounds + genome-structured tumour signal (`s_bio`) | B4 | reference pool | 65.4 | |
| real reference backgrounds, discriminative labels (`s_ref_disc`) | B5 | reference pool | 33.0 | |
| real reference backgrounds + all signal kinds (`s_ref`) | B4/B2 | reference pool | 65.8 | |
| cancer-deviation subspace signal (`s_canc`, 4 seeds) | B7 | reference pool + its cancer flag | 68.1 / 63.3 / 68.6 / 62.6 | |
| canc, pretrained on the fixed healthy scale (`s_canc_h`) | B7 | as above | 67.7 | |
| hybrid latent 0.4 + ref + bio + canc (`m_hybrid`) | B6 | as components | 65.6 | |
| latent 0.8 + generic 0.2 (`m_lat_gen`) / generic → latent curriculum (`c_gen2lat`) | B6 | — | 64.6 / 63.0 | |
| focused latent: always 7 classes, n 110–190, calibrated effect (`s_focus`, 200k) | B1 | — | 68.9 | 68.5 |
| latent, 500k tasks (`l_latent`; seed 1: `l_latent_s1`) | B1 | — | 68.7 / 68.9 | 68.8 / 68.7 (hpca100) |
| canc, 300k tasks (`l_canc`) | B7 | as canc | 68.6 at 80k → 65.5 at 300k | |
| focused latent + canc, 500k (`l_focus_mix`) | B6 | as canc | 68.8 (160k), 68.2 (500k) | |
| canc / canc + latent, warm-started from `l_latent`@500k, 60k (`w_canc`, `w_canc_mix`) | B6/B7 | as canc | 69.0 / 68.7 | |

**Findings** (observed unless marked as a hypothesis):
1. **Class-conditional generative priors work; discriminative-label priors do not.** Labels from random functions of the
   background (`latent_disc`, `ref_disc`) give much worse models. The real problem looks like classes as shifted
   distributions over a shared nuisance background.
2. **A purely synthetic latent-factor prior is as good as any real-data prior.** Real reference backgrounds (`ref`, `bio`,
   `canc`) bring no reliable gain. Priors with real backgrounds **degrade with longer pretraining** (`l_canc` 68.6 → 65.5),
   while the synthetic latent prior keeps improving slowly (66.3 at 100k → 67.5 at 500k on PCA-125).
   *Hypothesis:* with only 1,276 real background vectors and a fixed 64-dimensional cancer subspace, the model learns
   features of the reference pool that do not transfer.
3. **Seed variance is as large as the differences between priors.** Training sits at chance level for 20–60k tasks,
   then drops sharply (`outputs/figures/training_curves_*.png`). Four seeds of `s_canc` give 68.1 / 63.3 / 68.6 / 62.6,
   depending on when each leaves the plateau (loss < 1.5 at 30k vs 62k tasks). Warm-starting from a converged latent
   model removes that failure mode. Long latent runs are stable across seeds (68.8 / 68.7 full CV). **Single-seed
   differences of 1–3 pp between 100k-task runs are not meaningful.**
4. Calibrating the task distribution to ARTEMIS (`s_focus`: 7 classes, context sizes and effect sizes like the real task)
   reached the long-run latent level at 40% of the tasks. It was not better on full CV (68.5).

## 5. Inference-time methods and ensembles

All dev inner, base `s_latent`@80k on PCA-100 (66.3 with 16 permutations):

| Method | Dev inner |
|---|---|
| 32 instead of 16 class permutations | 67.1 (used for all finalists) |
| Feature-subset bagging, 16 bags × 70% of raw columns | 66.5 |
| Random PC sign-flip test-time augmentation | 66.3 |
| Fold-local fine-tuning (300 steps on tasks resampled from the partition's own training rows, alternating with prior batches, lr 1e-4 / 3e-5) | 66.0 / 66.0, worse log loss; dropped |
| PFN + L2 LR blend | 67.3 |
| Shrinkage LDA | 64.6 alone (log loss 4.2: unusable in probability blends) |
| Final-checkpoint 5-PFN ensemble (`F_ens5`) | 69.5 |
| `F_ens5` + LR | 69.3 |
| + TabPFN-3.5 B1 | 69.8 (not adopted: +0.4 pp is within noise; not a custom PFN) |

Ensembling diverse PFNs gives a consistent ~+0.6–1 pp (full CV: F_ens5 − F_latent_long +0.6, CI [−0.9, 2.1]). Adding
LR gives a further +1.2 [−0.0, 2.4] on full CV, the only PFN-side contrast whose interval nearly excludes zero.

## 6. Finalists (frozen before any full-CV run)

The rule, in code (`runs.FINAL`): take the final checkpoint of each run (no mid-run checkpoint picking) and pick its
representation by dev inner accuracy. The ensemble includes every run whose final checkpoint reaches ≥ 68% dev inner.
That gives 5 members:
- `l_latent`@500k hpca100
- `s_focus`@200k hpca50
- `w_canc`@60k hpca125
- `w_canc_mix`@60k hpca125
- `l_focus_mix`@500k hpca100

`s_canc` was excluded because its 68% seed is one of two modes. The ensemble is an equal-weight probability average, so
no weights are learned.

The full-CV numbers are in the summary table. Per-class recall (full CV, %):

| | Breast | Cholangio | Colorectal | Gastric | Lung | Ovarian | Pancreatic |
|---|---|---|---|---|---|---|---|
| F_latent | 79 | 67 | 76 | 79 | 41 | 69 | 65 |
| F_latent_long | 67 | 71 | 74 | 83 | 51 | 72 | 68 |
| F_ens5 | 69 | 73 | 73 | 80 | 50 | 73 | 71 |
| F_ens5 + LR | 73 | 74 | 76 | 79 | 49 | 72 | 71 |

- Lung is the hardest class: 15–18% of lung specimens are called Breast.
- Ovarian is confused with Breast (14–17%) (`outputs/figures/confusion.png`).

Paired patient-level bootstrap (2,000 resamples, top-1 difference in pp, 95% CI; `outputs/paired_bootstrap.csv`):

| Contrast | vs Phase I L2 LR | vs Phase I TabPFN-3.5 PCA-125 |
|---|---|---|
| F_latent | +0.4 [−2.4, 3.5] | −0.5 [−3.5, 2.4] |
| F_latent_long | +0.4 [−3.5, 4.5] | −0.5 [−3.6, 2.7] |
| F_ens5 | +1.1 [−2.6, 4.9] | +0.1 [−2.8, 3.0] |
| F_ens5 + LR | +2.2 [−1.0, 5.7] | +1.2 [−1.4, 3.8] |

Specialized vs generic prior at equal budget (F_latent − F_generic): **+16.9 [12.8, 21.1]**.

## 7. LOOCV (optional)

Leave-one-out over all 226 patients (`cli full <name> --loo`; `outputs/loo_results.csv`). Phase I LOOCV, from its
extension report: L2 B3 69.0, TabPFN-3.5 B3 PCA-125 65.5, MLP 72.1.

| Model | Top-1 | Macro-F1 | Top-2 | Bal. acc. | AUROC | Log loss |
|---|---|---|---|---|---|---|
| F_latent_long | 68.6 | 68.3 | 82.3 | 69.2 | 92.3 | 0.945 |
| F_ens5 | 69.5 | 69.4 | 83.2 | 70.4 | 92.5 | 0.937 |
| F_ens5 + LR | 71.2 | 70.8 | 86.3 | 71.7 | 92.8 | 0.897 |

LOOCV agrees with repeated CV within ~1 pp. With n = 226, one LOOCV estimate has a binomial SE of ~3 pp.

## 8. Cost

- **Model:** 0.83M parameters, bf16, peak training memory 24 GB at batch 32 (with tasks of up to 264 rows × 126 tokens).
- **Pretraining throughput:** alone on the H100, ~350 tasks/s, so 100k tasks take 4.7 min and 500k take ~25 min. Most runs
  here shared the GPU with 1–2 others, so wall-clock minutes in `LEADERBOARD.md` and `cost_vs_accuracy.png` are inflated.
- **Total pretraining:** 6.2 run-hours over 26 runs, about 3.5 GPU-hours of wall-clock because runs overlapped. Total
  project GPU use is well under the plan's 20 GPU-hour budget. The generic SCM dump ran on 17 CPU workers.
- **Inference:** priors are pretrained once and reused for every fold, so there is no per-fold training. One PFN with 32
  permutations takes ~0.1 s per outer fold; the 25-fold protocol takes ~3 s per PFN and ~12 s for the 5-PFN ensemble.
  The +LR ensemble takes ~2 min, dominated by fitting LR on 2,322 features.

## 9. Answers to the plan's questions

- **Strongest custom PFN.** Standalone: `l_latent`, a 0.83M-parameter cell-token nanoTabPFN pretrained for 500k tasks on the
  synthetic latent-factor class-conditional prior, at 68.8% repeated CV. The 100k-task version (`s_latent`) is equally
  good on full CV (68.8%). The best PFN-only system is the 5-model ensemble at 69.4%.
- **Prior that produced it.** The latent-factor prior (B1/B3): low-rank Gaussian backgrounds with randomized spectra and
  noise; class mean shifts that are dense, sparse or in the background subspace; log-normal per-specimen signal amplitude;
  Dirichlet prevalences; label noise. Its real-data-based variants (cancer-deviation subspace, reference backgrounds) help
  only through ensemble diversity.
- **Gain from specialization.** +16.9 pp over a comparable generic-prior model (51.9 → 68.8). Between specialized
  priors, differences are ≤ 2 pp and not distinguishable from seed variance.
- **Pretraining and capacity needed.** ~40–80k tasks to leave the plateau, ~100k (5 GPU-minutes) for most of the
  performance. 500k adds ≤ 1 pp, and a 2.5M-parameter variant was not worth pursuing.
- **Versus ordinary classifiers and full TabPFN.** The custom PFN ties both: +0.4 vs L2 LR and −0.5 vs TabPFN-3.5
  PCA-125, both CIs spanning zero. On the dev protocol, with ≈120 training specimens, it beats both (68–69 vs 65.0 and
  62.7–64.4). The PFN + LR ensemble is nominally best at 70.5%, but its intervals still include zero.
- **Promising directions.**
  1. More labelled data, e.g. using the independent LUCAS lung cancers as extra Lung context. This changes the task
     definition, so it was not done here, but Lung is the weakest class.
  2. A prior for the Breast / Ovarian / Lung confusions.
  3. Ensembles over seeds of the stable long latent run.
  4. Raw-feature (unreduced B1/B3) pretraining with feature subsampling, since TabPFN on raw B1 is the most complementary
     Phase I model.
- **Confidence.**
  - Low for any difference under ~3 pp. All results are exploratory on a cohort examined repeatedly since Phase I.
  - The dev protocol was used for ~590 evaluations. The best dev numbers (69–70%) are optimistically biased,
    and the dev-only gain from healthy-referenced inputs did not reproduce on the full protocol.
  - Full-CV repeats share patients, so they are not independent validation.
  - The safest reading: a tiny, cheaply pretrained, specialized PFN matches the best published-style baselines here (68–70%),
    and the remaining gap to 75% is not closed by priors, architecture, pretraining length or ensembling.
  - An external fragmentomics cohort is the right test of whether any of this generalizes.
