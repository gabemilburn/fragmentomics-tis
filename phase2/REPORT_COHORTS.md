# Phase II — FinaleDB cohort audit and study recommendations

Audit date 2026-12-01. Source: FinaleDB public API (`/api/v1/seqrun`, all 2,579 runs, raw JSON in
`metadata/finaledb_seqruns.jsonl`) plus S3 `Content-Length` for every hg19 fragment file. Manifest with one row per run:
`metadata/manifest.csv` (`p2/cohorts.py`). Tables: `metadata/by_study.csv`, `study_x_label_{patients,runs}.csv`.

## 1. What FinaleDB contains

FinaleDB lists **8 publications**. Mathios/LUCAS, Yu (gastric), Meng (bladder) and the other cohorts used in DELFI/DFT/ELSM
benchmarks are **not** in FinaleDB; only Cristiano and Jiang overlap with those benchmarks.

| Study (pub id) | Assay / source | Runs | Patients | hg19 GB | Median frags | Platform, read length | Status |
|---|---|---|---|---|---|---|---|
| Cristiano 2019 (8) | WGS plasma | 540 | 479 | 159.4 | 39.4 M | HiSeq 2000, 2x100 | **processed** |
| Jiang 2015 (6) | WGS plasma | 225 | 225 | 51.3 | 32.7 M | HiSeq 2000, 2x75 | **processed** |
| Snyder 2016 (1) | WGS plasma | 60 | 60 | 46.0 | 47.8 M (8 runs > 200 M) | HiSeq 2000, 39-101 bp (mixed) | **processed** |
| Sun 2019 (7) | WGS plasma | 31 | 25 | 4.8 | 22.5 M | HiSeq 2000, 2x75 | **processed** |
| Adalsteinsson 2017 (9) | ULP-WGS plasma | 1,508 | 1,501 | 31.0 | 1.6 M (~0.05x) | HiSeq 2500, 2x100 | not processed (expansion option) |
| Burnham 2018 (3) | WGS urine | 141 | 141 | 16.4 | 15.9 M | | excluded: urine |
| Rabinowitz 2019 (4) | WGS/WXS, prenatal | 74 | 12 | 40.1 | 66.0 M | | excluded: NIPT, no cancer labels |

All processed studies have hg19 and hg38 fragment files (`frag.tsv.bgz` + tabix index). **hg19 was selected** because
every ARTEMIS/Mathios asset (5 Mb bins, epigenetic bins, GC targets, reference panels) is hg19; no liftover was used.

## 2. Labels, patients and duplicates

Harmonized labels (`cohorts.LABELS`): FinaleDB disease strings mapped to cancer type (Breast, Colorectal, Lung, Ovarian,
Pancreatic, Gastric, Cholangiocarcinoma [= "Bile duct cancer"], Duodenal, Liver [HCC], ...), `Healthy`, and **non-cancer
disease controls kept separate from healthy**: HBV carriers and cirrhosis (Jiang), IBD and SLE (Snyder), liver-transplant
recipients (Sun). FinaleDB provides no stage, age, sex or treatment fields for these studies (all null).

Patient grouping rules (`cohorts.patient_of`; patient IDs are namespaced by study, never fabricated):

- **Cristiano**: DELFI patient from the audited crosswalk (`audit/cristiano_id_map.csv`, 423 runs) or from ARTEMIS
  `Lung_Monitoring/dynamics.csv` matched on patient + day (`CGPLLU244_D-7` -> `PGDX10624P5`; 59 runs, 15 of them in the
  ARTEMIS TOO matrix). Otherwise the sample name with `_Rep` / `_D<day>` stripped.
  - 16 healthy `_Rep` runs are technical replicates of other healthy runs -> same patient.
  - 59 lung-monitoring runs = serial draws of 19 patients (3-6 per patient) -> same patient; at most one per patient may enter a split.
  - CGPLPA95 has two runs of the same specimen (PGDX17740P; EE88324 is labelled *healthy* in DFT metadata - a DFT error).
  - 2 runs (EE87808, EE87930) have no sample record or disease in FinaleDB -> label `Unknown`, own group, excluded from labelled analyses.
  - 4 ARTEMIS TOO lung specimens (CGLU316/344/369/373, `*P5`) are **not** in FinaleDB -> matched overlap is 222/226.
- **Sun**: `.rep1/.rep2` suffixes are replicate runs of one patient (CRC: 18 runs, 12 patients).
- **Jiang, Snyder**: one run per sample name; no evidence of repeats. Snyder `BH01` is a pooled healthy plasma, not one person.
- Cross-study: no shared identifiers; Jiang and Sun are both CUHK cohorts but of disjoint disease groups. No deduplication
  across studies is possible from metadata; none is expected.

## 3. Study x harmonized label (unique patients, selected studies)

| Label | Cristiano | Jiang | Snyder | Sun | # studies |
|---|---|---|---|---|---|
| Healthy | 246 (262 runs) | 32 | 4 (1 pooled) | 0 | 3 |
| Breast | 54 | 0 | 6 | 0 | 2 |
| Colorectal | 27 | 0 | 3 | 12 (18 runs) | 3 |
| Lung | 35 (79 runs) | 0 | 9 | 0 | 2 |
| Pancreatic | 34 (35 runs) | 0 | 8 | 0 | 2 |
| Ovarian | 28 | 0 | 2 | 0 | 2 |
| Liver (HCC) | 0 | 90 | 3 | 0 | 2 |
| Gastric | 27 | 0 | 0 | 0 | 1 |
| Cholangiocarcinoma | 25 | 0 | 0 | 0 | 1 |
| Duodenal | 1 | 0 | 0 | 0 | 1 |
| Other cancers (bladder, esophageal, head & neck, kidney, prostate, skin, testicular, uterine) | 0 | 0 | 2-3 each | 0 | 1 |
| HBV / Cirrhosis | 0 | 67 / 36 | 0 | 0 | 1 |
| IBD / SLE | 0 | 0 | 4 / 4 | 0 | 1 |
| Liver transplant | 0 | 0 | 0 | 13 | 1 |

**Confounding.** Every class except Colorectal, Liver and the small Snyder groups occurs in one study only; Gastric and
Cholangiocarcinoma are Cristiano-only, HCC is essentially Jiang-only (3 Snyder). Healthy controls bridge Cristiano, Jiang
and (weakly) Snyder; Sun has **no healthy controls**. Snyder is internally heterogeneous (read lengths 39-101 bp, depth
22 M - 1 B fragments; the deep runs are healthy/selected cancers), so Snyder label is confounded with depth/protocol.
Platform is HiSeq 2000 everywhere, but read length differs (Cristiano 100, Jiang/Sun 75, Snyder 39-101).

## 4. Extraction QC and resources (all 856 selected runs processed)

Measured on this machine (20 cores, 104 GB RAM, H100 unused for extraction), 14 extraction workers, 4 download threads:
**261.4 GB downloaded, 41.7 billion fragments, 0 failures**, median download 4.8 s/run (~150 MB/s aggregate),
median extraction 28 s/run (0.76 s per million fragments per worker; 1.04 B-fragment BH01 took 571 s), ~47 min
wall-clock for the bulk campaign. Cache: 2.27 GB (2.7 MB/run). Fragment files were deleted after extraction
(URL, size and md5 kept in `cache/<entry>/meta.json`). Peak RSS per worker ~16-18 GB is dominated by the shared,
memory-mapped hg19 arrays (~13 GB shared); private memory ~1.5-2 GB.

Study-level QC (`metadata/qc_by_study.csv`, per run in `features/qc.parquet`; medians):

| | Cristiano | Jiang | Snyder | Sun |
|---|---|---|---|---|
| fragments (M) | 39.4 | 32.7 | 47.8 | 22.5 |
| retained (MAPQ>=30, chr1-22/X, <1 kb) | 93.0% | 92.4% | 88.7% | 81.5% |
| median fragment length (bp) | 167 | 171 | 147 | 149 |
| fraction < 100 bp | 0.05% | 0.1% | 25.3% | 6.7% |
| short/long (100-150 / 151-250) | 0.22 | 0.12 | 0.66 | 0.93 |
| mean fragment GC | 42.1% | 40.5% | 39.4% | 34.2% |
| depth (x, retained) | 2.0 (min 0.06) | 1.7 | 1.9 | 0.97 |

The fragment-length distributions differ grossly between studies (Cristiano FinaleDB files contain no fragments
< 99 bp; Snyder includes single-stranded-library-like short fragments; Sun is GC-poor and short-shifted). Size ratios,
length histograms and end motifs are therefore strongly study-dependent before any harmonization.

QC flags (`metadata/qc_flags.csv`): **EE86274 (Snyder IH01, healthy) is truncated in FinaleDB** (chr17 partial,
chr18-22/X absent; row count equals FinaleDB's own fragNum) -> exclude. EE87874 (Cristiano CGCRC304) has only 1.26 M
fragments (0.06x). EE87808/EE87930 lack labels. CGPLPA95 has two runs of one specimen.

Not processed, with cost at measured throughput: Adalsteinsson 2017, 1,508 runs, 31 GB, ~1.6 M fragments each
(~5 min download + ~5 min extraction). It was left out because it is ultra-low-pass (~0.05x), only breast/prostate,
mostly serial draws, and has no healthy controls, so it cannot support a multiclass TOO task or healthy-reference
harmonization. Resumable with `python -m p2.cli extract --set Adalsteinsson2017` after setting `selected` for pub 9.


## 5. Recommendations

| Setting | Recommendation |
|---|---|
| **Within-study (primary)** | **Cristiano 7-class TOO**: the 222 ARTEMIS-TOO specimens available in FinaleDB (Breast 54, Pancreatic 34, Ovarian 28, Gastric 27, Colorectal 27, Lung 27, Cholangiocarcinoma 25; one specimen per patient), with the 214 DELFI healthy controls as reference/detection controls. Exclude the 44 later lung-monitoring draws and the 16 healthy `_Rep` runs (or group them by patient), the duodenal case, and the 2 unlabelled runs. |
| Within-study (secondary) | **Jiang 4-group liver cohort** (HCC 90 / HBV 67 / cirrhosis 36 / healthy 32, one run per patient). It is not multicancer but is the only other cohort with enough patients per class; useful for HCC vs non-cancer liver disease. Snyder (<= 9 per class) and Sun (CRC 12, transplant 13, no healthy) are too small for within-study modelling. |
| Pooled studies | Cristiano 7 classes (+ optional HCC from Jiang = 8 classes). **HCC would be almost entirely study-driven** (Jiang only; 3 Snyder), so any HCC accuracy reflects study identity unless harmonization is shown to remove the study signal. Snyder adds 2-9 patients to 5 Cristiano classes, but with very different length profiles; use as an external check rather than pooling. Sun adds 12 CRC patients without healthy controls. |
| Cross-study | A **multiclass leave-one-study-out benchmark is not feasible**: no held-out study contains the Cristiano classes with usable support (Snyder ~28 patients across 5 shared classes; Sun CRC only; Jiang HCC only). Feasible: **binary cancer vs healthy**, train Cristiano (207 cancers vs 214 healthy), test Jiang (HCC 90 vs healthy 32, with HBV/cirrhosis as non-cancer) and Snyder (cancers vs 3 healthy individuals); Sun cannot be evaluated for detection (no healthy). Optional tiny external TOO check: Cristiano-trained model on Snyder's shared-class patients, reported descriptively. |
| Healthy-reference harmonization | Suitable: **Cristiano** (214 independent healthy; drop `_Rep` duplicates) and **Jiang** (32 healthy) support study-specific healthy centring/scaling or ComBat with healthy anchors. Snyder: only 3 healthy individuals + 1 pool (one truncated), so it needs shrinkage/pooled variance or an external panel. Sun: **no healthy controls**, so it needs a reference-free per-sample normalisation or an external fixed panel (e.g. the published ref54 arms or Cristiano healthy), treated as adaptation to an unseen study. Study and label are confounded for most classes; batch correction cannot identify HCC-vs-study or Snyder protocol effects. |

**Primary cohort:** Cristiano (TOO 222 + healthy 214), extracted and validated. **Expansion:** Jiang (detection and
harmonization anchor). **Optional/small external:** Snyder (excluding IH01), Sun. **Documented, not processed:**
Adalsteinsson (ULP-WGS), Burnham (urine), Rabinowitz (NIPT).

All four selected studies are fully extracted (`features/rows.csv` lists 856 runs with study, label, patient, crosswalk),
so the recommended cohorts can be formed without further downloads.

