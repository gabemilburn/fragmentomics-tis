# Phase III log (nanoTabPFN for ARTEMIS TOO)

Running log; newest entries last. Times UTC. Spec: `../nanoTabPFN-plan.md`.

## Resume

```bash
cd fragmentomics-tis/phase3
../.venv/bin/python -m p3.cli train <run>          # runs defined in p3/runs.py; checkpoints -> /home/ubuntu/fragmentomics/p3_store/runs/<run>/
../.venv/bin/python -m p3.cli dev <run> --reps pca50 --ckpts all   # development protocol -> outputs/dev_results.csv
../.venv/bin/python -m p3.cli full <name>          # 25 saved outer folds -> outputs/full_results.csv, outputs/full_pred/
../.venv/bin/python -m p3.generic --shards 1600    # generic SCM prior dump (resumable) -> p3_store/generic_scm/
```

## 2026-12-02

- 23:00 Start. Read plan, Phase I reports. Cloned nanoTabPFN and TFM-Playground to `/home/ubuntu/fragmentomics/data/ext/`.
- **A1 (pretrained checkpoints):** nanoTabPFN ships no checkpoint (only a 150-row x 5-feature binary prior dump); TFM-Playground
  has no downloadable nanoTabPFN checkpoint either. Nothing suitable for 7 classes / 50-2,322 features exists, so A1 is
  reported as not applicable rather than run outside its supported range.
- **Independent reference pool found:** the ARTEMIS repo's detection cohorts carry the identical 2,322 features:
  Cristiano detection healthy (215), LUCAS train/test (853), liver-risk (208) = 1,276 specimens, none of them TOO specimens or
  TOO patients (asserted in `data.reference`). Used *without labels* to estimate covariance / as real backgrounds, so those
  priors are fold-independent and pretrained once (plan section 8 allows independent reference samples).
- Quick classical calibration (repeat 0/1 outer, not used for selection): L2-LR C=1 67.7/66.4, shrinkage LDA full 69.9/66.4,
  whitened PCA-k + LR 64-65 -> Gaussian class-conditional structure is a sensible prior; whitening loses information.
- Design: nanoTabPFN cell-token architecture with class embedding, pre-LN, fused SDPA (0.83M params default). Synthetic and
  real tasks share one train-local pipeline (standardize -> PCA-k, scores scaled by the leading component so relative
  variances are kept). Priors = background (latent / emp / ref) x class signal (dense / sparse / subspace / genomic) x
  labels (conditional / discriminative); effect-size range calibrated so an LR probe's accuracy spans ~0.25-0.9 (real ~0.65).
- Perf: cuDNN SDPA re-plans per shape (0.3 s/step); disabled -> 0.066 s/step, ~400 tasks/s at batch 32.
- Generic SCM dump (nanoTabICL prior, 1,600 shards x 64 tasks, 264 rows, 16-200 features) running on 17 CPU workers.

## 2026-12-03

- 00:40 Session resumed after a dropped connection (the s_emp run died at 29k tasks; restarted). Done before the drop:
  generic SCM dump (1,600 shards), `s_latent` and `s_latent_disc` (100k tasks, ~4.5 min each on the H100).
  Dev (inner, best rep): `s_latent` 66.3% (pca100, 80k), `s_latent_disc` 59.3%; LR reference 65.0% inner / 67.7% outer-0.
  Training shows a long plateau at chance (loss ~1.79) until ~20-30k tasks, then a sharp drop.
- Long jobs now run detached (`setsid nohup ./queue.sh ...`) so they survive a disconnect.
- Queue: s_emp, s_bio, s_ref_disc, s_ref, s_generic (train + dev on pca25/50/100).
- 01:00-01:45 Screening (dev inner acc, best ckpt x rep; SE ~1.6-2 pp): `s_latent` 66.3, `s_bio` 65.4, `s_emp` 62.4,
  `s_latent_disc` 59.3; LR 65.0. Tests on `s_latent`@80k pca100:
  - feature-subset bagging (16 bags x 70% of raw columns): 66.5 (no gain).
  - fold-local fine-tuning on tasks resampled from the partition's own training rows (`p3/finetune.py`, 300 steps,
    lr 1e-4 or 3e-5, alternating with latent-prior batches): 66.0 / 66.0, slightly worse log loss. Dropped.
  - post-hoc blends (`./blend.sh`, equal weights over stored dev predictions): +LR 67.3, +s_bio+LR 67.1.
- Hypothesis: `col_norm` standardizes every PCA column inside the model, discarding the relative PC variances
  (whitening hurt LR earlier). Added `scale_emb` (log column-scale embedding); screening `s_latent_nocn` and `s_latent_se`.
- Round 2 queued: `l_latent` (500k tasks), `l_latent_wide` (dim 192, 6 layers, 500k).
- Concurrent jobs: training now caps itself at 50% of GPU memory.
- 01:30 More screening (dev inner): `s_ref` 65.8, `s_ref_disc` 33.0 (discriminative labels on real backgrounds fail),
  **`s_generic` 50.6** (generic SCM prior at the same 100k budget: specialization is worth ~+16 pp).
  `s_latent`@80k on other representations: B3 modality-wise PCA 63.7, B1 mPCA 60.4, B1 PCA-50 60.8; healthy-referenced
  z-scores (independent healthy reference cohort, n = 984) + PCA (`hpca<k>`): hpca50 66.8, hpca100 66.5. LR on healthy z
  65.3-66.5 (C 0.01-1). Shrinkage LDA 64.6 (overconfident: log loss 4.2). 32 label permutations 67.1 vs 16: 66.3;
  PC sign-flip TTA 66.3 (no gain). Blends with B1/mPCA PFNs + LR: 67.0-67.1. Everything lands at 66-67 inner.
- New: `cancer` signal kind / `canc` prior (class signals in the span of reference-cancer minus healthy-mean deviations),
  `RowPFN` (patient-level tokens, 3.5M params) and `s_row`.
- 02:00 Results (dev inner): `l_latent` 500k: 67.5 (pca125); 100k -> 500k tasks is worth only ~+1 pp while synthetic loss
  keeps falling (0.60 -> 0.52), so capacity/compute is not the bottleneck; `l_latent_wide` (dim 192, 6 layers) was stopped.
  `s_latent_se` 66.3, `s_latent_nocn` 66.8 (column scale handling does not matter), `m_hybrid` 65.6, `s_row` (patient
  tokens) 57.7. TabPFN-3.5 (Phase I config) on the same dev protocol: PCA-50 64.4, PCA-125 62.7 (outer-0 69.5 / 69.0).
- **`s_canc` + healthy-referenced PCA: 68.1 (hpca100 @80k), 67.1-68.1 across checkpoints and k** - best single model so
  far. Blend with `l_latent`@500k pca125: 68.8. Queued `s_canc_h` (pretraining tasks on the same fixed healthy scale)
  and `l_canc` (300k), plus `s_focus` (7 classes, calibrated effect sizes), `c_gen2lat`, `m_lat_gen`.
- 02:25 `s_canc_h` 67.7 (= s_canc; matching the fixed scale in pretraining does not matter). `c_gen2lat` 63.0,
  `m_lat_gen` 64.6 (generic SCM tasks hurt in curriculum and mixture). `s_focus` (200k): pca125 67.5, **hpca50 68.9**;
  `l_latent`@500k **hpca100 68.7** (vs 67.5 on pca125): healthy-referenced inputs are a consistent ~+1 pp across priors.
  Equal-weight PFN ensemble l_latent(hpca100) + s_focus(hpca50) + s_canc(hpca100): **70.0** inner (68.6 outer-0);
  adding LR: 68.7. Queued `l_focus_mix` (latent+canc, focused tasks, 500k), `l_canc` (300k), `s_canc_s{1,2,3}`.
- Lesson: never run 4 trainings at once (OOM); `pkill -f` patterns also match the invoking shell.
- 02:50 `l_canc` (300k): hpca100 64.6 @40k, **68.6 @80k**, 66.2 @160k, 65.5 @300k - the real-background prior overfits
  with longer pretraining, unlike the synthetic latent prior. **Seed variance is large**: `s_canc` seeds 0/1/2 give
  hpca100 67.5/62.6/68.5 at 100k; seed 1 left the chance-level plateau late (loss < 1.5 at 62k vs 30-40k tasks).
  Single-seed differences of 1-3 pp between priors at 100k are therefore not meaningful.
- Warm starts: `w_canc` / `w_canc_mix` continue `l_latent`@500k on canc (/ canc+latent) for 60k tasks at lr 3e-4.
- 03:20 `l_focus_mix` (500k): hpca100 68.2 (68.8 at 160k). `w_canc` 60k: 67.7-69.0 across checkpoints, `w_canc_mix` 68.7.
  `s_canc_s3` 62.6 (seeds now 68.1 / 62.6 / 68.5 / 62.6: bimodal). Warm-starting from `l_latent` removes that mode.
- **Finalists frozen** (`runs.FINAL`; rule in the code comment) and run once on the 25 saved outer folds (`full_queue.sh`):
  F_generic 51.9, F_latent 68.8, F_latent_long 68.8, F_focus 68.5, **F_ens5 69.4**, **F_ens5_lr 70.5** (top-1, mean over
  5 repeats). Phase I on the same partitions: L2 68.3, TabPFN-3.5 PCA-125 69.3. The +1-2 pp dev advantage of
  healthy-referenced PCA does not reproduce on the full protocol (F_latent_long 68.8 = F_latent 68.8).
- Finalist checkpoints copied to `checkpoints/` (committed, 23 MB). Next: TabPFN-3.5 B1 (unreduced) as an external ensemble
  member (Phase I's most complementary model), report.
- 03:30-03:50 TabPFN-3.5 B1 (Phase I pipeline, seed 0): 64.1 full CV vs Phase I 67.1 (88% identical predictions; seed
  sensitivity from per-estimator feature subsampling). As an ensemble member: +0.4 pp dev, not adopted.
  Robustness (after freezing): `l_latent_s1` (seed 1) full CV 68.7 vs 68.8 for seed 0.
  Paired bootstrap vs Phase I (`outputs/paired_bootstrap.csv`): every PFN / ensemble CI spans zero vs L2 LR and TabPFN;
  specialized vs generic +16.9 [12.8, 21.1]. Figures in `outputs/figures/`. REPORT_PFN.md written.
  LOOCV (`cli full --loo`): F_latent_long 68.6, F_ens5 69.5; F_ens5_lr running.
- 04:10 LOOCV: F_latent_long 68.6, F_ens5 69.5, F_ens5_lr 71.2 (Phase I LOO: L2 69.0, TabPFN PCA-125 65.5, MLP 72.1).
  Report finalized. Stopping here: further dev-protocol search would chase noise (seed / selection variance ~2-3 pp).
