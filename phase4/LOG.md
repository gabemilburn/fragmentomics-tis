# Phase IV execution log

Resume: every stage is idempotent. `thin` / `extract-adal` skip entries whose extraction is complete,
`run` skips tasks whose cache file exists (`outputs/<run>/cache/`, not committed), failures are retried.

## 2026-12-10

- Phase II refactors (backward compatible, Phase II tests pass, extraction `config_hash` unchanged so the 856-run cache
  stays valid): `assemble.bins_from_arrays` (B2 bins from in-memory arrays), `pipeline.run(job=, is_done=, log_path=)`
  (pluggable per-file job), `extract.write` (atomic npz + meta write split out of `extract`).
- `features.b2` reproduces Phase II's `b1_ref54` + `b2_epi` rows exactly (max |Δ| = 0) at full depth (tested on 2 entries,
  including the two-run specimen CGPLPA95 → deepest run EE88323).
- Cristiano cohort: 222 FinaleDB specimens = ARTEMIS TOO cohort minus CGLU316/344/369/373 (not in FinaleDB); 222
  patients; class counts Breast 54, Pancreatic 34, Ovarian 28, Gastric 27, Colorectal 27, Lung 27, Cholangiocarcinoma 25.
  Outer partitions: Phase I `outer_splits.csv` restricted (tested identical), re-verified with `p1.splits.verify`.
- Thinning target: 1,640,257 rows = median `frags_hg19` of the 1,508 FinaleDB Adalsteinsson2017 runs. Rows are drawn from
  the whole fragment file (before the MAPQ ≥ 30 / width filters, which the extractor then applies), uniformly without
  replacement, `default_rng([seed, entry number])`, seeds 1–3. Each file is verified byte-identical (md5) to the file
  Phase II extracted and its streamed row count must equal Phase II's. One specimen (1,256,193 rows) is below target and
  keeps every row in all three seeds. EE87786 check: thinned features correlate with full depth at r = 0.95 (cov), 0.56–0.59
  (short/long ratio), 0.92 (arm z), 0.89–0.90 (epi); ~1.53M of 1.64M rows pass the filters.
- 02:37–02:44 UTC: `thin` over the 222 runs (58.5 GB streamed, 12 workers), 0 failures; files deleted after extraction.
- Sparse-bin rule (`min_bin_fragments: 10`: a bin needs ≥ 10 filtered 100–250 bp fragments, else its coverage/ratio/epi
  value is missing; arm means use defined bins only; coverage z-scaling uses defined bins only) is applied identically at
  both depths. It never triggers for Cristiano: 0 missing values at full depth and in all three thinned runs.
- Adalsteinsson mapping verified (`cohorts.adalsteinsson_runs`, `metadata/adalsteinsson_runs.csv`): all 1,508 FinaleDB
  runs join SRA RunInfo (PRJNA396639) by SRR with identical sample names; 7 are deep WGS libraries (excluded); the paper's
  Supplementary Data 1 covers 1,497 of 1,501 ULP runs and agrees with the sample-name patient and cancer type for every
  one; patient ↔ dbGaP subject is one-to-one (528 patients: 400 breast, 128 prostate). Primary draw = the paper's
  first-time-point sample (412 patients), else the lowest draw index (116). All primary draws: HiSeq 2500, 100 bp reads.
  The 4 runs without Supplementary Data 1 rows have no tumour fraction (imputed fold-locally in the metadata baselines).
- 02:45–02:50 UTC: extraction of the 528 primary draws into the Phase II cache with the unchanged Phase II pipeline
  (8 workers, 0 failures, median 1.60M rows). A first launch over all 1,501 ULP runs was stopped after 5 entries; its 2
  primary draws were kept, its 9 partial downloads deleted, and 3 extra non-primary entries remain in the Phase II cache
  (unused).
- Harness smoke test on Cristiano full depth, repeat 0 fold 0: majority 25.0, L2 LR 63.6, RBF SVM 65.9, KRR 63.6,
  TabPFN 59.1, PFN latent 56.8, PFN focused 56.8, PFN generic 38.6 (top-1 %, n = 44).
- THEMIS (Bie et al. 2023, Nat Commun 14:6042, PMC10533817) context: localization among *detected* cancers only,
  random forest on methylation + short/long coverage of 18 ATAC-derived clusters; seven-type top-1 75/139 (54%) in the
  test cohort and 153/289 (53%) in training. These figures were read from the PMC copy via an automated summary of
  Fig. 6b and should be checked against the article before citation. The THEMIS cohort (542 train / 238 test cancers) is
  larger than the released TEANA matrix (521 / 228).
- 02:42–03:01 UTC: `run cristiano_full`: 450 tasks (18 models × 25 partitions) in 1,107 s, 0 failures, 0 SVM
  calibration fallbacks. Per-task median runtimes: XGBoost 462 s, elastic-net LR 94 s, RF 90 s, MLP 64 s, others ≤ 4 s.
  MLP tasks carry the Phase I 300-epoch ConvergenceWarning (unchanged settings).
- Harness check: full-depth top-1 PFN ensemble + LR 63.2, KLR 62.5, L2 LR 60.8, TabPFN 59.4; the published ARTEMIS
  LOO ensemble gives 66.2 on the same 222. Phase I predictions on the released B2 matrix (same partitions) restricted to
  the 222 are 1–5 points higher than the reconstruction (`reconstructed_vs_released.csv`).
- 03:01–04:02 UTC: `run cristiano_s1 cristiano_s2 cristiano_s3 bie adalsteinsson`: 1,894 tasks in 3,774 s, 0 failures.
  PFN context: one block on Cristiano (n_train 176–180 ≤ cap), three stratified blocks on Bie (521) and Adalsteinsson
  (422–423); PCA k = 100 except Bie (96 = rank cap).
- Added to `collect` after seeing the depth result: per-feature full-vs-thinned correlation by modality (arm z 0.98,
  coverage 0.61, chromatin 0.46–0.48, ratio 0.36), and Adalsteinsson metrics by ichorCNA tumour-fraction stratum.
  Both are descriptive; neither changes any model or primary result. Also added the paper's detected subset (207 of
  the 222) as context for full depth.
- Results and interpretation: `REPORT.md`.
