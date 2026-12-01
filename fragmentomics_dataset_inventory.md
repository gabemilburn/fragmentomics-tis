# cfDNA fragmentomics benchmark datasets and repositories

## Scope and access conventions

This inventory accompanies the experimental plan for comparing logistic/kernel methods, random forests, XGBoost, CatBoost, MLPs and TabPFN. Phase I prioritizes sample-level extracted features from published WGS studies; Phase II uses deidentified fragment coordinates. Open code, open features and open raw sequencing are distinct access categories.

The availability descriptions below reflect the prior literature/repository review, not a fresh file-level audit. Public documentation does not guarantee that every matrix, label or split can be downloaded. Reported sample counts are study-wide unless specified; unique patients can be fewer than samples. Do not sum rows because cohorts overlap.

## 1. Published benchmark inventory

| Study | Assay | Reported size / task | Code | Extracted features / data | Priority |
|---|---|---|---|---|---|
| TEANA-Top (2026) | WGS | 423 samples; 208 cancer, 7 types | Open | Explicitly documented matrices and metadata | First |
| DFT end-motif study (2026) | WGS | Multiple cohorts; detection, potential cancer-type task | Open | Paper reports matrices and annotations released; verify files | First |
| ARTEMIS–DELFI (2024) | WGS | 226 cancer patients plus controls; 7 types | Open | Public code/data archives; exact inputs/splits unverified | First |
| ELSM (2025) | WGS | 1,994 samples, 5 datasets; 10 types across datasets | Open | LUCAS example documented; full multiclass matrices unverified | High, conditional |
| DELFI (2019) | WGS | 423 total; 208 cancer, 7 types | Open | Labels/code open; complete ready-to-use matrix unverified | High |
| MOCDT (2026) | Multimodal cfDNA | 1,423 samples reported; 8 types | Open | Example inputs and trained models; full training data unverified | Secondary |
| FrEIA (2023) | WGS | 925 cancer samples, 321 controls, 3 cohorts | Open | Feature extraction/classifier code; complete matrices unverified | Secondary |
| Pan-cancer methylome/fragmentome compendium (2026) | cfMeDIP-seq | 1,294 overall; 473 baseline paired-end subset for fragmentomics | Open related code | Open figure-source archive; complete matrices unverified | Optional non-WGS |
| Zhang et al. (2026) | Low-pass WGS | 3,035 participants, 17 cancer types | On request | On request | High if obtained |
| Bandaru et al. (2026) | WGS | 185 longitudinal samples, 68 patients; immunotherapy response | Open | Open fragment files; extracted matrices unverified | Secondary task |
| FragMIL (2026) | WGS | 934 samples across 3 cohorts | Open | Mixed fragment access; complete benchmark matrices unverified | Phase II |
| UNITE (2026) | Shallow WGS | 1,690 selected participants reported; cancer detection | Open | Public archive; complete sample-level matrices unverified | Phase II |
| Helzer et al. (2026) | 105-gene targeted panel | 1,950 patients, 10 types | Not identified | No public training features identified | Outside initial scope |

## 2. Dataset-by-dataset links and notes

### TEANA-Top — Epigenomic modifications define chromatin states to regulate cell-free DNA fragmentomics

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC13493819/
- Repository: https://github.com/hellosunking/cfDNA-epiTE
- Reported files under `4.TEANA.models/`: `Cristiano.matrix`, `Cristiano.cancer.matrix`, `Cristiano.metadata`, `TEANA-Top.R`, `TEANA-Dx.Cristiano.R`, `Bie.matrix`, `Bie.testing.list`.
- Features: approximately 80 transposable-element fragmentomic statistics, including short-fragment proportions, CCCA motifs, motif diversity, RSD and E-index.
- Published reference: 56.7% cancer-type accuracy across seven classes (208 cancer cases).
- Fit: compact feature matrix and direct published comparison. Verify matrix orientation, labels, preprocessing and original folds.

### DFT — Frequency-domain transformation of cfDNA end-motif profiles

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC13298836/
- Repository: https://github.com/Upupdownn/DFT_code
- Cohorts include Cristiano, Jiang, Mathios and Yu, as reported in the prior review.
- The paper reports released extracted motif matrices, sample annotations and tumor-fraction estimates. Motif representations at k=4, 5, 6 correspond to 256, 1,024 and 4,096 possible motifs before any additional transformations.
- Fit: dimensionality and sample-efficiency experiments. Original task is primarily detection; cancer-type prediction on a multicancer subset may constitute a new benchmark. Verify exact released data and split files.

### ARTEMIS–DELFI — Genome-wide repeat landscapes in cancer and cell-free DNA

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11323656/
- Repository: https://github.com/cancer-genomics/artemis2024
- Code/data archive: https://zenodo.org/records/10627372
- ARTEMIS archive: https://zenodo.org/records/10627372/files/artemis2024.zip
- DELFI LUCAS workflow: https://zenodo.org/records/10627372/files/reproduce_lucas_wflow.zip
- Published reference: approximately 68% top-1 and 83% top-2 tissue-of-origin accuracy conditional on detection at 90% specificity.
- Fit: compare fragmentomic features alone, repeat abundance features alone and combined representations. Repeat features may require sequence information unavailable in coordinate-only FinaleDB files. Confirm archive contents and which cohort each workflow represents.

### ELSM — Early–late fusion neural network

- Paper: https://doi.org/10.1093/bib/bbaf599
- Repository: https://github.com/llb895/ELSM/
- Reported 1,994 samples across five cohorts and 13 fragmentomic modalities; median tissue-of-origin accuracy 68.3%.
- Repository documents `dataset/`, `model/`, `sample_level_evaluation_strategy_result/` and `result/`. LUCAS and independent lung validation examples are documented; full multicancer training matrices are not confirmed.
- Fit: especially useful for feature fusion, if the relevant sample-level data are available.

### DELFI — Cristiano et al., Genome-wide cell-free DNA fragmentation in patients with cancer

- Paper: https://www.nature.com/articles/s41586-019-1272-6
- Repository: https://github.com/cancer-genomics/delfi_scripts
- FinaleDB: https://finaledb.research.cchmc.org/
- Reported 215 controls and 208 cancer patients across seven cancer types; original top-1/top-2 tissue-of-origin accuracy 61%/75%.
- Code and sample annotations are open; look for `sample_reference.csv`, `02-fragment_gc.r`, `04-5mb_bins.r`, `05-summarize_data.r` and `06-gbm_full.r`. A complete ready-to-use matrix was not confirmed. Check ARTEMIS archives and supplementary data before re-extracting features.
- Fit: foundational reference and Phase II cross-check.

### MOCDT — Multimodal integration

- Paper: https://academic.oup.com/bioinformatics/article/42/Supplement_1/btag274/8726288
- Repository: https://github.com/Ewha-AI/MOCDT
- Reported 732 training and 691 test samples, eight cancer types. Top-1 accuracy 75.2% in the detection-conditioned setting; cancer-only accuracy reported as 76.45%.
- Modalities: fragment-size ratios, CNV and methylation. Repository includes `data/`, `inference_data/`, `model/`, `AE_run.py`, `GCN_run_cv.py` and `GCN_inference.py`. Example inference samples and pretrained models are documented, but complete matrices are unverified.
- Fit: fragment-size-only experiment and separate multimodal comparison if full data are obtainable; not a pure WGS fragmentomics baseline.

### FrEIA — Moldovan et al.

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC10829758/
- Repository: https://github.com/mouliere-lab/FrEIA
- Reported 925 cancer samples and 321 controls across three cohorts. Features include fragment-end trinucleotides, lengths and CNV.
- Open feature extraction/classifier code supports CSV features; complete original matrices and multiclass labels need verification.
- Fit: additional representations and detection/clinical prediction tasks.

### Pan-cancer methylome and fragmentome compendium — Nature Cancer (2026)

- Paper: https://www.nature.com/articles/s43018-026-01116-3
- Source data: https://zenodo.org/records/15191455
- Related code: https://github.com/pughlab/TGL48_Uveal_Melanoma and https://github.com/pughlab/LFS-early-detection-ctdna
- 1,294 samples overall, 473 baseline paired-end samples in fragmentomics analysis. Includes regional fragmentation, motifs, lengths and nucleosome footprints.
- Source-data archive is open; whether it contains complete sample-level fragmentomics matrices is unverified. cfMeDIP-seq enrichment makes this an optional cross-assay benchmark rather than ordinary WGS.

### Zhang et al. — Integrative cfDNA profiling from low-pass WGS (2026)

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC13437874/
- Reported 3,035 participants and 17 cancer types, with training n=1,814 and validation n=1,221. Validation top-1 accuracy 79.9%, macro-F1 0.784.
- Uses fragmentomic, copy-number and other sequence-derived features with a stacked ensemble.
- Code and datasets reported available upon reasonable request. Request anonymized feature matrices, sample labels, modality definitions and fixed splits rather than raw reads if possible.

### Bandaru et al. — Regional end-motif entropy and immunotherapy response

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC13322381/
- Repository: https://github.com/epifluidlab/headneck
- Open fragment archive: https://zenodo.org/records/15738112
- Controlled raw WGS: https://ega-archive.org/studies/EGAS50000001286
- 185 longitudinal specimens from 68 patients. Uses 500 kb regional motif diversity, truncated SVD and TabPFN.
- Fit: precedent for TabPFN; secondary response-prediction task, not cancer-type classification. Group splits by patient. Confirm whether precomputed rMDS matrices are released.

### FragMIL — Fragment-token multiple-instance learning

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC13702332/
- Repository: https://github.com/DrYong290526/FragMIL-Fragment-Token-Multiple-Instance-Learning-Framework
- Code archive: https://doi.org/10.5281/zenodo.21222682
- Reported 934 samples across Cristiano, Jiang and LUCAS cohorts. Compares fragment-token learning to coverage, DELFI, motif and size baselines.
- Fit: Phase II pipeline reference. Cristiano/Jiang fragment data originate from FinaleDB; LUCAS access may require EGA authorization. Verify released matrices and splits.

### UNITE (2026)

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC13353424/
- Repository: https://github.com/nrlab-CRUK/UNITE-paper
- Archive: https://doi.org/10.5281/zenodo.18280971
- Uses shallow WGS (~0.1x); reported selected cohort of 1,690 participants. Primarily cancer detection; useful for low-depth feature extraction and cross-cohort evaluation. Inspect archive for feature-level release and cohort definitions.

### Helzer et al. — Commercial targeted cfDNA panel (2026)

- ASCO abstract: https://ascopubs.org/doi/10.1200/JCO.2026.44.16_suppl.3059
- Tempus abstract: https://www.tempus.com/publications/cell-free-dna-fragmentomics-as-an-enabler-of-tumor-of-origin-classification-using-a-commercial-targeted-cfdna-panel/
- 1,950 patients, ten cancer types, 105-gene Tempus xF panel; median validation AUC 0.794 reported.
- No open training data or code identified. Exclude from initial WGS benchmark; useful background for future targeted-panel work.

## 3. Phase II resources

| Resource | Link | Use |
|---|---|---|
| FinaleDB | https://finaledb.research.cchmc.org/ | Deidentified WGS fragment files; reported 2,505 samples from eight studies |
| FinaleDB documentation | https://finaledb.gitbook.io/finaledb-documentation | Metadata and download guidance |
| FinaleToolkit | https://github.com/epifluidlab/FinaleToolkit | Feature extraction from compatible fragment/BAM inputs |
| FinaleDB workflow | https://github.com/epifluidlab/finaledb_workflow | Reference preprocessing workflow |
| LEAF-1 | https://huggingface.co/datasets/jing-z/leaf1-pretraining-cfdna | FinaleDB-derived repackaging, reported 2,301 samples; verify availability and metadata |
| LUCAS raw data | https://ega-archive.org/studies/EGAS00001005340 | Controlled-access WGS lung cancer cohort |

FinaleDB fragment files preserve genomic coordinates but not actual sample-specific sequences; reference-inferred motifs are possible, while mutation signatures and some sequence-derived repeat features are not recoverable exactly.

## 4. Audit checklist and download order

For each resource, confirm: (1) exact downloadable matrix filenames and dimensions, (2) sample and patient IDs, (3) cancer-type labels and class counts, (4) original split assignments, (5) feature definitions and preprocessing scope, (6) license, genome build and cohort provenance, and (7) whether every file is unrestricted. Record inaccessible or missing inputs rather than filling them with assumptions.

Suggested order: TEANA → DFT → ARTEMIS–DELFI → ELSM → DELFI → MOCDT → FrEIA → Bandaru. Then pilot FinaleDB extraction with Cristiano, followed by additional cohorts. Consider requesting Zhang's feature matrices in parallel.

**Overlap warning:** TEANA, DFT, original DELFI, ARTEMIS–DELFI, FragMIL and some ELSM analyses use or may use the Cristiano cohort. FinaleDB and LEAF-1 overlap substantially. Track cohort provenance and patient identity; do not describe multiple feature sets on one cohort as independent external validation.

**Verification limitation:** This document consolidates the previously discussed literature and links. Repository contents, URLs, counts, accession-level access and reported metrics have not been independently re-audited for this file creation. Treat uncertain releases as candidates until checked, not as confirmed complete benchmarks.
