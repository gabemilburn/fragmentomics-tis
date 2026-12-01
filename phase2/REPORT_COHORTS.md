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

QC/RESOURCES_PLACEHOLDER

## 5. Recommendations

RECOMMENDATIONS_PLACEHOLDER
