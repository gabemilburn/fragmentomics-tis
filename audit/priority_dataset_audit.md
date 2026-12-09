# Audit of first- and high-priority datasets (file-level)

Audit date: 2026-12-01. Every number below was checked directly against the downloaded files. Local copies are in `/home/ubuntu/fragmentomics/data/` (about 3 GB in total; 179 GB is still free). Python venv with pandas/pyreadr: `/home/ubuntu/fragmentomics/.venv`.

## Summary

| Study | Ready-to-use matrix? | Labels | Splits | Published number reproducible from files? | Phase I usable |
|---|---|---|---|---|---|
| TEANA-Top | **Yes**: 423×80 (detection), 208×80 (7-class) | Yes | Seeds only (R caret `createFolds`), no fold files | Not yet (needs R gbm run); predictions not shipped | **Yes** |
| DFT | **Yes**: 6 cohorts × {4,5,6}-mer EDM (256/1024/4096) | Yes (+ subtype, stage, tumor fraction) | Seed only (sklearn `RepeatedStratifiedKFold`, rs=42), reproducible in Python | Not yet checked (needs runs) | **Yes** |
| ARTEMIS–DELFI | **Yes**: 226×2,322 (7-class TOO), 423×2,322 (detection) | Yes | LOO for the outer loop (deterministic); inner caret folds seed 1234 | **Yes**: 68.1% top-1 / 82.9% top-2 reproduced exactly from shipped CV scores | **Yes** |
| DELFI (2019) | **Yes, via ARTEMIS**: same Cristiano samples with DELFI-style cov/ratio (473 bins) + 39 arm z-scores | Yes (`sample_reference.csv`) | Not in repo | No (original 61%/75% TOO predictions not shipped) | **Yes** (see caveat) |
| ELSM | **No**: `dataset/` folders are empty and git history never held data | Table S1 has cohort counts only | Code: 5×10-fold, seed 42 | No | **No**, Phase II only (FinaleDB re-extraction) |
| Zhang et al. | **No**: "code and datasets … upon reasonable request" (re-confirmed in paper) | n/a | n/a | n/a | Only if a request succeeds |

## 1. TEANA-Top (`hellosunking/cfDNA-epiTE`, `4.TEANA.models/`)

- **License:** CC BY-NC-ND 4.0, for personal and academic use only. Note the ND clause if we redistribute derived matrices.
- `Cristiano.matrix`: 423 rows × (sid, Type, 80 features). Type: Control 215, cancer 208. No NaNs.
- `Cristiano.cancer.matrix`: 208 × 80. Breast 54, Pancreatic 34, Ovarian 28, Colorectal 27, Gastric 27, Bile 26 (= 25 cholangio + 1 duodenal), Lung 12. Its features equal the full matrix to within 5e-5 (rounding only).
- **Features:** 16 TE families × 5 statistics: `size` (short-fragment %), `motif` (CCCA %), `diversity` (MDS), `cover` (RSD), `E` (E-index). Built from hg38 re-alignment of Cristiano reads.
- `Cristiano.metadata`: sid / Group (8 classes) / stage (I 41, II 109, III 33, IV 22, X 3).
- **Bonus:** `Bie.matrix` is 1,201 × 96. It has the same 80 features plus 16 `DNAm` (methylation) features, because the Bie dataset is cfDNA WGBS. It contains 452 controls and 749 cancers across **7 types**: NSCLC 151, COREAD 140, PACA 118, STAD 110, LIHC 109, BRCA 65, ESCA 56. This is a larger multiclass set than Cristiano. `Bie.testing.list` gives the original train/test split (360 test samples). Caveat: the `LTR/Gypsy` column names are missing a dot (`sizeLTR/Gypsy`).
- **Protocol for the published 56.7% (118/208):** 7 one-vs-rest caret GBMs. Each is evaluated with 10×10-fold CV, folds from `createFolds(set$Type, k=10)` with seeds `c(71,89,37,11,53,41,7,29,61,13)`. The inner tuning is a 10×10 repeated-CV grid search. Each sample's probabilities are averaged over its 10 repeats, and the argmax over the 7 classes is the prediction (`stat.TEANA.top.R`). The folds can only be regenerated exactly in R/caret, and R is not installed here.
- **Detection reference:** TEANA-Dx AUC 0.96 on Cristiano; 85.1% sensitivity at 95% specificity.

## 2. DFT (`Upupdownn/DFT_code`, `data/`). MIT license.

| Cohort | n | Labels | Type breakdown |
|---|---|---|---|
| Cristiano | 423 | 215/208 | Healthy 215, BRCA 54, PAAD 34, OV 28, CRC 27, STAD 27, CHOL 26, NSCLC 12 |
| Jiang (HCC) | 225 | 135/90 | HCC 90, HBV 67, Cirrhosis 36, Healthy 32 |
| Mathios LUCAS | 287 | 158/129 | Healthy 91, Benign 67, Cancer 129 |
| Mathios independent | 431 | 385/46 | (external validation) |
| Yu study (gastric) | 249 | 139/110 | Healthy 130, Cancer 110, CNAG 8, CAG 1 |
| Yu validation | 167 | 94/73 | (external validation) |

- **Matrices:** `feature_matrix/<cohort>_{4,5,6}mer.tsv.gz`, samples × 256/1024/4096 columns. These are raw 5′ end-motif frequencies: every row sums to 1, there are no NaNs, and IDs match the metadata exactly.
- `tumor_fraction/` covers Cristiano, Jiang and Mathios (TF plus a 3-level group).
- **Preprocessing:** all coordinates are hg19. Cristiano and Jiang come from FinaleDB fragment files; Mathios and Yu come from BAMs.
- **DFT features are not shipped.** They are generated with `scripts/core/transform_features.py` (z-score, then softmax, then FFT; the processed variant keeps the half spectrum without DC). Cheap to run.
- **CV protocol:** `RepeatedStratifiedKFold(10 splits, 10 repeats, random_state=42)`. Out-of-fold scores are averaged over repeats. This can be regenerated exactly in Python.
- **Published reference:** ESM mean AUC 0.843 across datasets (raw 4-mer SVM baseline is about 15% lower). The paper is a detection paper. A 7-class task on Cristiano EDM would be a new benchmark, but the labels support it.

## 3. ARTEMIS–DELFI (`cancer-genomics/artemis2024`; Zenodo 10627372). GPL-3.0.

- The Zenodo `artemis2024.zip` is **identical** to the GitHub repo (file lists match). Only the repo copy is needed.
- **TOO matrix:** `code/cfDNA_Models/Multi_Cancer_TissueOfOrigin/Cohorts/Cristiano_Train.csv`, 226 × (id, Tumor_Type, 2,322 features), no NaNs.
  - Classes: Breast 54, Pancreatic 34, **Lung 31**, Ovarian 28, Gastric 27, Colorectal 27, Cholangiocarcinoma 25.
  - The 226 samples are 207 of the 208 Cristiano cancers (the duodenal case is dropped) plus **19 extra lung samples** (`*P5` IDs from the Cristiano lung-monitoring patients, not in the 423-sample set).
- **Feature groups:** `cov_` 473, `ratio_` 473, `zscore_` 39 (DELFI-style 5 Mb bins + arm z-scores); `states_` 420 (chromatin states); 131 histone-mark features (H3K27me3/H3K36me3/H4K20me1/H3K9me3); **786 ARTEMIS repeat k-mer families**. The family-to-class mapping is in `data/Kmer_Distributions/Expected.csv` (`total_kmers>1000`), which explains the hard-coded `/dcs04/...` path in the R script.
- **Detection matrix:** `Multi_Cancer_Detection/Cohorts/Cristiano_Train.csv`, 423 × 2,322 (healthy 215 / cancer 208), with the same features.
- **Also present:** `Lung_Detection` (`LUCAS_Train.csv`, `LUCAS_Test.csv`), `Liver_Detection` (`Liver_Risk_Train.csv`) and locked `.rds` models.
- **Protocol:** leave-one-out over the 226 samples, one SGE task each. Inside each task there are 10 GBM base learners (DELFI, Cov, Ratios, z-scores, LTR, LINE, Sat, SINE, RNA/DNA TE, Epi; caret 5-fold, seed 1234) and a GBM stacker. The paper's model is `ARTEMIS_DELFI_raw_Ensemble`.
- **Reproduction check, done:**
  1. I took `data/Cristiano_Detection/Results/Cross_Validation_scores.csv`, model `ARTEMIS_single_DELFI_SSLs_Ensemble`, with the threshold at 90% specificity (0.305, giving 193/208 detected).
  2. I added the lung-monitoring patients. The first version of this audit got n=210 here. **Corrected 2026-12-09: n=211.**
  3. On `data/Cristiano_TOO/Results/Cross_Validation_scores.csv` this gives **top-1 68.2% (144/211), top-2 82.9% (175/211)**, which matches the paper's Table 2 cell for cell (68% / 83%, n=211).
  4. Per class, top-1: Breast 79%, Bile 75%, CRC 65%, Gastric 75%, Lung 42% (13/31), Ovarian 70%, Pancreatic 67%.
  - **Subset definition** (from `code/Table2.Rmd`, Table 2 legend and Methods): the 192 detected cancers in the TOO matrix, plus the baseline draw of all 19 lung-monitoring patients. The 19 lung patients are **not** detection-gated, because they are not in the 423-sample detection cohort. The gate is the detection classifier's score, not tumor fraction: 67 of the 192 detected cancers have DFT tumor fraction 0.
  - **Why the first version had 210:** `Table2.Rmd` dedupes the lung patients after `dplyr::right_join`, which keeps the row order of `meta2.csv`. A pandas right merge keeps the row order of `dynamics.csv` instead. For CGPLLU271 that picks the day-259 post-treatment draw `PGDX17778P10`, which is not in the TOO matrix, rather than the baseline `PGDX17778P6`.
  - The per-sample list is `audit/artemis_too_detected_subset.csv`, written by `audit/artemis_too_detected_subset.py`. It has 226 rows, with `in_published_subset` flagging the 211. The 15 excluded samples are Pancreatic 7, Gastric 3, Breast 2, and one each of CRC, Ovarian and Bile.
- **Other figures from the same score files:**
  - Unconditional top-1 over all 226 samples: 65.9%.
  - DELFI-only base learner (`Mathios_DELFI`): 62.8% unconditional. On the detected subset (n=211) it gets 64.5% top-1 and 80.6% top-2; the first version reported 64.3% / 80.5% on n=210.
  - ARTEMIS-only: 57.1%.
- **Pipeline reference, not needed for Phase I:** `code/ARTEMIS_Pipeline` contains feature generation from BAMs. The repeat k-mers need read sequence, so they cannot be recovered from FinaleDB coordinate files.
- **LUCAS workflow** (`reproduce_lucas_wflow.zip`): this is the Mathios 2021 DELFI-LUCAS workflow, not Cristiano. Useful files:
  - `data/training-set.csv`: 365 × 997 (cov/ratio 473 each + 39 z-scores + 11 clinical).
  - `data/testing-set.csv`: 431 × 986.
  - `lucas-holdout-preds.csv`.
  - Cristiano DELFI-473 `.rds` objects. These are R S4/tibble objects that pyreadr cannot read, so they need R.

## 4. DELFI 2019 (`cancer-genomics/delfi_scripts`)

- `sample_reference.csv`: 423 patients with Patient ID, Timepoint ID, **WGS ID (PGDX…)**, Max MAF, Patient Type, Stage, mito %, and 39 arm z-scores.
  - Classes: Healthy 215, Breast 54, Pancreatic 34, Ovarian 28, Colorectal 27, Gastric 27, Cholangio 25, Lung 12, Duodenal 1.
- Scripts 00–06 are BAM → 5 Mb short/long bins → GBM (detection). There is no TOO code and no shipped feature matrix (`06-gbm_full.r` reads `../inst/extdata/*.rds`, which is not in the repo).
- **Practical answer:** use the ARTEMIS `cov_/ratio_/zscore_` columns as the DELFI feature set for the same 423/226 samples. **Caveat:** these are the Mathios-2021-style 473-bin features (GC-LOESS), not the exact 504-bin set from the 2019 paper. The original 61%/75% TOO is therefore not directly reproducible. The ARTEMIS `Mathios_DELFI` base learner (above) is the closest like-for-like DELFI TOO reference.

## 5. ELSM (`llb895/ELSM`)

- `ELSM/dataset/10-fold-cross-validation/` and `independent-validation/` contain only 1-byte `readme.txt` files. No data commit exists in history.
- The paper's "Data availability" points to Supplementary Table S1. I downloaded it to `data/supp_ELSM/`; it is just a table of cohort sizes.
- **Cohorts:** Cristiano 423, Jiang 225, LUCAS 287 (+ Mathios independent), Yu 249 (+ validation), Meng bladder 101 (Zenodo 6354928). All are hg19; Cristiano and Jiang come from FinaleDB.
- **13 modalities:** coverage, delfi, end, end_motifs, fragment, fragmenter, FSD, FSR, IFS, length, WPS, OCF, PFE.
- **Expected input format** (from `data_processing.py`): gzip CSV per modality per fold, with columns id, label, stage, then features.
- **TOO reference (Table S2):** 6 classes, lung excluded. ELSM first-choice accuracy: BRCA 0.73, CHOL 0.35, CRC 0.71, STAD 0.66, OV 0.28, PAAD 0.77, giving the median of 0.683.
- **Verdict:** not usable in Phase I. It is reproducible only by re-extracting the 13 modalities from FinaleDB fragments in Phase II.

## 6. Zhang et al. 2026

The paper's statement reads "The code and datasets … are available from the corresponding author upon reasonable request." Nothing is public. Send the request in parallel if we want it.

## 7. Cristiano sample-ID crosswalk (important for combining feature sets)

The three studies use different IDs for the same samples:

| Source | ID type |
|---|---|
| TEANA | FinaleDB entry IDs (`EE877xx`) |
| DFT | EGA run IDs (`EGAR…`) |
| ARTEMIS / DELFI | `PGDX…` WGS IDs |

I pulled FinaleDB's metadata for publication 8 (540 runs) via its public API (`/api/v1/seqrun?publication=8`) and built `audit/cristiano_id_map.csv` (Patient, PGDX, EE, EGAR, label, hg19 fragment count).

- All 423 TEANA IDs and all 423 DFT IDs resolve in FinaleDB. All 423 DELFI patients map.
- **TEANA and DFT share 421/423 samples.**
  - TEANA-only: `EE87808` (Bile, stage II) and `EE87930` (Control). Both have no patient name in FinaleDB.
  - DFT-only: `EE87892` (CGPLPA113, duodenal, labeled CHOL) and `EE88324` (a second run of **CGPLPA95**). DFT labels `EE88324` *Healthy*, but DELFI's `sample_reference.csv` and FinaleDB both say **pancreatic cancer**. This is a likely label error in DFT's Cristiano metadata.
- For the 421 shared samples, the labels agree perfectly between DELFI's reference and DFT.

## Open items / suggested next steps

1. Install R (no sudo here, so via micromamba) only if we need the exact caret folds for TEANA, or the DELFI-473 `.rds` objects. Otherwise use our own fixed, patient-grouped splits and report published numbers as approximate references.
2. Before benchmarking, decide on the common Cristiano TOO cohort:
   - TEANA/DFT: 208 cancers, 12 lung.
   - ARTEMIS: 226 cancers, 31 lung, no duodenal.

   The crosswalk gives an intersect of exactly 207 cancer samples present in all three feature sets (checked).
3. Phase II: ELSM and original-DELFI reproduction both need FinaleDB fragment re-extraction (hg19 `frag.tsv.bgz` per sample, sizes listed in the FinaleDB API).
