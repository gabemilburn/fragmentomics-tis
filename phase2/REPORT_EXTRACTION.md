# Phase II — extraction pipeline and B1 validation

Plan: `../phase2_fragmentomics_extraction_plan.md`. Code: `p2/` (README.md for commands). Cohort audit:
`REPORT_COHORTS.md`. Feature definitions and upstream provenance: `config/feature_definitions.md`. Log: `LOG.md`.

## Summary

- **One streaming pass per FinaleDB hg19 fragment file** produces a 2.7 MB cache of sufficient statistics. The cache
  covers every family in the plan: B1 coverage/ratio/arm, B2 chromatin-state/histone coverage, 1-bp length histogram,
  256 end-motif counts and a 500 kb regional motif grid. Normalisation, GC target and reference panels are applied at
  assembly, so the cache never needs re-reading of fragments.
- **856 runs from 4 plasma WGS studies extracted, 0 failures**: 261 GB downloaded, 41.7 B fragments, ~47 min of wall time
  with 14 workers. Fragment files were deleted afterwards. All families were re-assembled from cache alone after deletion.
- **B1 reconstruction vs published ARTEMIS–DELFI (437 matched Cristiano specimens).** Median feature-wise Pearson r
  (across patients): coverage 0.90, ratio 0.93, arm z 0.96, chromatin states 0.91, histone 0.91. Once the
  common per-bin offset is removed (see §3), each sample's profile matches the published one at r >= 0.996
  (coverage, ratio, B2) and 0.96 (arm z).
- **Matched 7-class TOO, 222 specimens, Phase I folds.** Reconstructed vs published B1:
  - L2: 61.1% vs 62.3% top-1 (paired −1.2 ± 1.8 pp).
  - TabPFN: 61.0% vs 65.8% (−4.8 ± 0.8 pp).
  - Top-2 is −2.9 pp for both models.
  - The reconstructed B1 is a close but **not interchangeable** substitute. Models must not be trained on one and
    applied to the other: cross-application drops to 15–22% top-1 because of systematic offsets.

## 1. Pipeline

| Stage | Module | Notes |
|---|---|---|
| Metadata/cohorts | `meta.py`, `cohorts.py` | all 2,579 FinaleDB runs, S3 sizes, labels/patients/crosswalk (`REPORT_COHORTS.md`) |
| Reference | `reference.py` | UCSC hg19 FASTA (md5 verified) -> per-chromosome base codes + C/G cumulative counts (memory-mapped, shared by workers); bins/targets/panel with md5 (`config/asset_manifest.json`) |
| Extraction | `extract.py`, `pipeline.py` | pyarrow streaming reader (64 MB blocks), vectorized NumPy accumulation (`bincount`), bounded download -> extract -> delete queue (<= 2 x workers files on disk), atomic `stats.npz` + `meta.json` (config hash, md5s, runtime, peak RSS), resume by config hash |
| Assembly | `assemble.py` | B1/B2 exactly as upstream from cached counts; length/motif/MDS; QC; model-ready derived tables |
| Validation | `validate.py` | agreement vs published, plots, matched classification reusing Phase I `models`/`evaluate`/`metrics` |

Fragment schema (verified on files): `chrom` (b37 names, no `chr`), 0-based `start`, exclusive `end`, `mapq`,
`strand`. Rows are lexicographically chrom-sorted. The modal `end - start` is 166, matching Picard's median insert size,
so width = end − start. CCCA is the most frequent reference end 4-mer (2.2%), the known cfDNA signature, which confirms
the orientation and the coordinate convention.

Tests (`tests/test_extract.py`, 12 pass): R≥4 rounding emulation for GC%, "within"-bin boundary rules incl.
overlapping epigenetic bins, forward/reverse-complement motif extraction with N and boundary handling, GC-weight
dropping of untargeted strata, length-class endpoints. Re-extracting a sample reproduces every cached array bit-for-bit.

### Cached sufficient statistics (per run)

`n_cgw[chr, GC%, width]`, `delfi[532 bins, 5 length classes, GC%]`, `epi[559 bins, 5, GC%]`, `motif[6087 x 256]`,
invalid-endpoint and MAPQ histograms, contig counts, exclusion counts by reason. These are sufficient to recompute,
without fragments:

- the upstream fragment-level GC weighting with **any** per-chromosome GC target, including targets restricted to
  other width ranges (from `n_cgw`);
- raw and corrected short/long counts for any bin mask;
- the classic 151–220 long class;
- any length histogram;
- motif frequencies and MDS at 500 kb or 5 Mb.

What the cache cannot reproduce without fragments:

- other bin geometries;
- fragment-level filters not in the cache (blacklist overlap, other MAPQ thresholds);
- GC computed on other spans (e.g., read-only GC);
- motifs of other k or positions;
- length classes that split the cached classes [1,99], [100,150], [151,220], [221,250], [251,999] at the region level.

## 2. Pilot (10 Cristiano runs: 7 cancer classes + 3 healthy, 21–84 M fragments)

77 s wall-clock including downloads. Schema, dimensions and exclusion accounting were checked: rows = retained +
excluded by reason, and valid + invalid motif endpoints = 2 × retained. Each sample's ratio profile correlated
0.92–0.99 with the published values, B2 0.84–0.90, and coverage only 0.62–0.79. That coverage shortfall was traced
to a bin offset shared by all samples (§3) before scaling up. Throughput: 0.5–0.8 s per million fragments per
worker. Peak private memory is ~1.5–2 GB per worker; the hg19 arrays add ~13 GB of shared page cache.

## 3. B1 / B2 agreement with the published ARTEMIS–DELFI matrix

Matched set: 437 Cristiano specimens with a published row (222 TOO cancers, 214 healthy, 1 duodenal), one run per
PGDX. IDs were matched through the audited crosswalk and dynamics patient/day; features were matched by
bin-derived names, never by row order. Both assemblies are hg19.
Files: `validation/agreement_summary.csv`, `agreement_features.csv`, `agreement_overview.png`, `agreement_scatter.png`.

| Group | Features | Feature-wise r (median / 10th pct) | Spearman (median) | Sample-wise r (median / 10th pct) | ... after removing common bin offset | median nRMSE | median sd ratio |
|---|---|---|---|---|---|---|---|
| cov_ | 473 | 0.903 / 0.741 | 0.879 | 0.703 / 0.656 | 0.997 | 2.00 | 0.96 |
| ratio_ | 473 | 0.934 / 0.895 | 0.934 | 0.976 / 0.952 | 0.994 | 0.39 | 0.94 |
| zscore_ (Cristiano healthy ref) | 39 | 0.961 / 0.885 | 0.801 | 0.580 / 0.183 | 0.964 | 0.42 | 0.92 |
| zscore_ (published ref54 panel) | 39 | 0.961 / 0.885 | 0.801 | 0.388 / 0.165 | 0.960 | 0.52 | 1.01 |
| states_ (B2) | 420 | 0.914 / 0.794 | 0.907 | 0.855 / 0.832 | 0.998 | 0.97 | 1.08 |
| histone (B2) | 131 | 0.908 / 0.791 | 0.906 | 0.899 / 0.868 | 0.997 | 0.93 | 1.08 |

No missing values and no constant columns in either matrix. All 473 + 473 + 39 B1 columns and all 551 B2 columns were
reproduced with identical names. B2 bin numbering was verified against the published column set.

**Interpretation and discrepancies**

1. **The per-bin offset is the dominant difference.** The published coverage profile is nearly uncorrelated with bin
   GC (r ≈ −0.03 for an example sample). Ours, after the identical target55 weighting, correlates −0.57; without
   weighting it is +0.43. The residual (ours − published) is almost the same in every sample (sd across samples 0.08
   vs mean |offset| 0.57), and its average correlates with bin GC (−0.67) and mappability (−0.41). Removing it
   restores sample-wise r ≥ 0.99.
   - It is therefore a fixed processing difference, not sample-level noise. The likely causes are alignment and
     duplicate handling (FinaleDB bwa-mem on b37 vs the JHU pipeline) and the GC target. All shipped targets
     (target55/54/20) give the same result.
   - Because the offset is common to all samples, per-feature standardisation inside a model removes it. Feature-wise
     correlations across patients (0.90–0.96) are the relevant agreement for modelling.
2. **A few bins disagree beyond the offset.** Coverage has 38/473 features with r < 0.7 (low-GC 4q, 16q, 21q, 22q).
   Ratio has only 1 below 0.7 (ratio_410, chr16:45–50 Mb, r = 0.26).
   - chr16:45–50 Mb and chr11:45–50 Mb (cov_320) carry the largest upstream `filtered.bases` (74 kb and 205 kb). This
     suggests the published features were generated with the `filters.hg19` blacklist applied, even though the
     shipped `03-bin_corrected.r`/`x1_bin_corrected.r` compute the filtered table and then discard it. Across all
     bins, though, the residual is unrelated to `filtered.bases` (Spearman 0.07), so the blacklist explains only
     these outliers.
   - Applying the blacklist would need fragment-level overlap flags. These are not in the cache, and the
     `filters.hg19.rda` regions are an R S4 object not readable here. **Unresolved.**
3. **Arm z-scores.**
   - Feature-wise agreement is high (median 0.96; 21q lowest at 0.56).
   - Neither reference reproduces the published scale. With the published ref54 panel the median |mean offset| is
     3.3 z-units; with the Cristiano FinaleDB healthy panel (leave-one-out for healthy members, `.loo.zscore`) it is
     1.3. This is expected: a reference panel processed by a different pipeline carries the same systematic bin
     offset into the arm means.
   - Pre-z-score arm values are not available for the published data, so they could not be compared.
   - Reproduction reference (here): Cristiano healthy. Model-ready default (`features/b1_ref54.parquet`): the fixed
     published ref54 panel, which is study-independent and leakage-free. Fold- or study-specific panels belong to the
     modelling stage; the pre-reference arm means are in `b1_prereference.parquet`.
4. **Other processing differences.**
   - Cristiano FinaleDB files contain no fragments < 99 bp. This does not affect short = 100–150 bp, but it affects
     length and ultrashort statistics.
   - The 4 ARTEMIS lung specimens (CGLU*) are absent from FinaleDB.
   - Published features include no cohort-wide preprocessing for cov/ratio/B2 (per-sample scaling only), so nothing
     needs to be undone. zscore_ embeds an undocumented panel.

**Verdict.** The pipeline reproduces the ARTEMIS B1/B2 construction exactly from coordinates (same rules, bins, GC
target, scaling, names). The values agree well across patients but carry a fixed processing offset. The result is
retained as **"FinaleDB-B1" (`b1_ref54`, `b1_prereference`)**, a distinct representation and not a drop-in replacement
for the published matrix.

## 4. Matched classification (A4.3)

222 TOO specimens = ARTEMIS TOO ∩ FinaleDB (Breast 54, Pancreatic 34, Ovarian 28, Gastric 27, Colorectal 27, Lung 27,
Cholangiocarcinoma 25). Setup:

- The Phase I outer partitions (`phase1/outputs/manifests/outer_splits.csv`: 5 repeats × 5 grouped stratified folds)
  were restricted to these specimens; every class remains in every fold.
- L2 logistic regression was tuned with the Phase I rule: inner 3-fold grouped CV, macro-F1, the 12 saved candidates,
  and fold-local VarianceThreshold + StandardScaler.
- TabPFN used the pinned v3.5 configuration (8 estimators).
- The reconstructed zscore_ uses the Cristiano healthy panel, which is disjoint from all TOO patients and carries no
  labels, so it is leakage-safe.

Files: `validation/classification_{summary,paired,per_repeat,predictions}*.csv`.

| Matrix | Model | Top-1 | Macro-F1 | Top-2 |
|---|---|---|---|---|
| published B1 | L2 | 62.3 ± 1.2 | 61.3 ± 1.0 | 79.5 ± 1.2 |
| published B1 | TabPFN | 65.8 ± 1.2 | 65.0 ± 1.3 | 79.0 ± 1.3 |
| reconstructed B1 | L2 | 61.1 ± 1.1 | 60.2 ± 1.5 | 76.6 ± 0.9 |
| reconstructed B1 | TabPFN | 61.0 ± 1.2 | 59.3 ± 1.1 | 76.1 ± 1.4 |
| train published -> test reconstructed (diagnostic) | L2 / TabPFN | 15.5 / 22.3 | 8.1 / 14.5 | 42.1 / 42.5 |

Means ± SD over the 5 repeats. Paired differences (reconstructed − published, per repeat):

| Model | Top-1 | Macro-F1 | Top-2 |
|---|---|---|---|
| L2 | −1.2 ± 1.8 pp | −1.0 ± 1.4 | −2.9 ± 0.4 |
| TabPFN | −4.8 ± 0.8 pp | −5.7 ± 0.8 | −2.9 ± 2.3 |

Per-group TabPFN diagnostic (same folds):

| Group | Published | Reconstructed | Paired difference | Train-published -> test-reconstructed |
|---|---|---|---|---|
| cov_ | 59.8 | 55.7 | −4.1 ± 1.8 | 15.7 |
| ratio_ | 54.1 | 52.4 | −1.6 ± 1.8 | 48.8 |
| zscore_ | 62.9 | 59.8 | −3.1 ± 1.8 | 27.4 |

The loss is spread over all three groups and is smallest for ratios. Ratios are also the only group whose
published-trained models transfer to reconstructed features (48.8% vs 52.4%), consistent with their near-zero offset.
Published results on this 222 overlap match Phase I (226 specimens: L2 62.6%, TabPFN 67.1%). Those full-cohort
numbers are context only.

## 5. Other assembled families (all 856 runs; `features/`, column manifest `features/columns.csv`)

| Table | Shape | Content |
|---|---|---|
| `b1_prereference.parquet` | 856 × 985 | cov_ (473), ratio_ (473), pre-reference arm means (39) |
| `b1_ref54.parquet` | 856 × 985 | model-ready B1 with zscore_ vs published ref54 panel |
| `b2_epi.parquet` | 856 × 551 | 420 states_ + 131 histone bins |
| `length_counts.parquet` / `length_freq_50_350.parquet` | 856 × 303 / 301 | integer counts 50–350 bp + under/overflow; frequencies |
| `motif4_counts.parquet` / `motif4_freq.parquet` | 856 × 260 / 256 | 256 4-mer counts + 4 invalid totals; frequencies |
| `mds_5mb.parquet` | 856 × 622 | regional MDS on 621 5-Mb bins + global MDS |
| `large/mds_500kb.parquet` (gitignored) | 856 × 6087 | regional MDS, 500 kb |
| `large/{delfi,epi}_bin_counts.parquet` (gitignored) | long | raw/corrected short/long counts per bin and sample (batch-correction inputs) |
| `qc.parquet` | 856 × 46 | rows, exclusions by reason, MAPQ, length/GC summaries, depth, per-chromosome counts, zero-count bins, runtime |
| `rows.csv` | 856 | study, label, group, patient, PGDX, crosswalk source, timepoint/replicate, selection |

Fine-resolution (500 kb) motif counts were practical (6087 × 256 per run inside the 2.7 MB cache), so both grids are
available. The 5 Mb grid is aggregated exactly from 500 kb (both aligned at 0). No batch correction or study-wise
normalisation was applied. Count tables (lengths, motifs, bin counts) are kept separate from per-sample-scaled
continuous features (cov_/ratio_/B2/MDS).

**Reassembly without fragments.** After all fragment files were deleted, `python -m p2.cli assemble` regenerated every
table above for 856 runs in a fresh process in 17 s (16 workers).

## 6. Resources

| Item | Value |
|---|---|
| Runs extracted / failed | 856 / 0 (one stalled download was re-run after switching the process pool to forkserver) |
| Downloaded | 261.4 GB hg19 `frag.tsv.bgz` (deleted after extraction; URL, bytes, md5 retained) |
| Fragments read | 41.7 B |
| Extraction | median 28 s/run, 0.76 s per M fragments per worker; max 571 s (1.04 B fragments) |
| Wall-clock | ~47 min bulk (14 workers, 4 download threads, ~150 MB/s) |
| Memory | ~1.5–2 GB private per worker + ~13 GB shared memory-mapped hg19 arrays |
| Disk | cache 2.27 GB; hg19 arrays 15 GB (outside git); features 35 MB (git) + 52 MB large |

Resume or extend: `python -m p2.cli extract --set selected` skips cached runs. Add a study by marking it `selected`
in `cohorts.py` and re-running `cohorts`, `extract` and `assemble`.

## 7. Unresolved issues before modelling

1. Blacklist (`filters.hg19`) application in the published features. Unreadable S4 asset; affects a few bins
   (cov_320, ratio_410). Decide whether to drop those bins or obtain the regions in BED form.
2. Arm z reference: choose the modelling reference (fixed ref54, Cristiano healthy, or study-specific healthy, fitted
   inside folds). Raw arm means are cached.
3. Study-dependent length distributions (Cristiano has no < 99 bp; Snyder 25% < 100 bp; Sun short-shifted).
   Length, ratio and motif features are heavily study-confounded and need harmonization before pooling.
4. Exclude EE86274 (Snyder IH01, truncated in FinaleDB). Decide on EE87874 (0.06x) and on one run per specimen/patient
   (`_Rep`, lung-monitoring draws, CGPLPA95).
5. TabPFN loses ~5 pp on reconstructed vs published B1 (L2 ~1 pp). If exact published-level B1 is required, the
   remaining gap is upstream alignment, which FinaleDB coordinates cannot change.
