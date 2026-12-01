# Phase II — Feature extraction and cohort selection

## 1. Objective and scope

Build a reusable, preliminary extraction pipeline for publicly available FinaleDB plasma WGS fragment files. Extract a broad, predefined collection of sample-level statistics in one processing campaign, reconstruct the Phase I B1 representation, and validate it against the published ARTEMIS–DELFI matrix. Concurrently audit the available cohorts and recommend which studies and classification tasks to use in subsequent Phase II modeling.

This is an extraction and validation work package, not the full Phase II modeling experiment. Do not implement or optimize batch correction yet, perform sequencing-depth/downsampling experiments, train a foundation model, or extend the model search. The pipeline must retain the information needed for later normalization, batch correction and feature selection without re-reading the original fragment files for the specified feature families.

Read `phase1_fragmentomics_experiment_overview.md`, `priority_dataset_audit.md`, `REPORT.md` and `REPORT_EXTENSION.md` for context. Reuse existing sample crosswalks, repositories, saved folds and modeling code where possible. Keep Phase I outputs unchanged.

## 2. Two parallel workstreams

| Workstream | Goal | Dependency |
|---|---|---|
| A: Extraction and validation | Inspect ARTEMIS definitions, implement extraction, pilot on Cristiano samples, reconstruct B1 and validate | Start immediately using known Cristiano mappings |
| B: Cohort audit | Audit FinaleDB metadata, estimate resource requirements and recommend studies | Start immediately, without downloading bulk fragment files |

After both the extraction pilot and cohort audit are complete, finalize the eligible sample manifest and launch the bulk extraction campaign. A failed pilot should trigger debugging before scaling, not repeated processing of the entire cohort. Download and extraction may overlap using bounded queues. Do not download every FinaleDB entry indiscriminately; prioritize eligible plasma cancer cohorts and their appropriate reference controls. Document any additional cohorts that would be useful but are not processed in this campaign.

## 3. Sources and reference methodology

**ARTEMIS/Mathios is the authoritative feature definition for overlapping Phase I features.** FinaleToolkit is a convenient extraction engine, not the authority when implementations differ. Where exact ARTEMIS replication is impossible from coordinate-only files, implement the closest justified approximation, name it explicitly, and report differences. Do not silently substitute the original Cristiano-2019 DELFI implementation for the Mathios-style representation.

- ARTEMIS paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11323656/
- ARTEMIS repository: https://github.com/cancer-genomics/artemis2024
- ARTEMIS archive: https://zenodo.org/records/10627372
- Mathios DELFI methodology: https://www.nature.com/articles/s41467-021-24994-w
- DELFI3: https://github.com/cancer-genomics/delfi3
- Original DELFI scripts: https://github.com/cancer-genomics/delfi_scripts
- FinaleDB: https://finaledb.research.cchmc.org/ and https://finaledb.gitbook.io/finaledb-documentation
- FinaleToolkit: https://github.com/epifluidlab/FinaleToolkit and https://epifluidlab.github.io/FinaleToolkit/documentation/user_guide/features.html
- Fragmentomics harmonization reference: https://pmc.ncbi.nlm.nih.gov/articles/PMC12100915/

Inspect the actual ARTEMIS repository, including the epigenetic extraction code and the Mathios/LUCAS workflow archive already identified in the audit. Before implementation, produce a concise feature-definition manifest documenting the exact relevant upstream files, commit hashes, intervals, fragment filters, boundary rules, length cutoffs, GC correction procedure, normalization, reference-control requirements and output column ordering. Do not infer these details solely from feature names or the discussion below. In particular, verify whether counts use fragment midpoint, overlap, starts or another convention; verify inclusive/exclusive length endpoints and the exact definitions of `cov_`, `ratio_` and `zscore_`.

## 4. Workstream A — Extraction pipeline

### A1. Data and reference inputs

Use FinaleDB indexed, deidentified fragment-coordinate files for plasma paired-end WGS. Inspect the schema, coordinate convention, mapping-quality fields and metadata on representative files before designing readers. Select one supported genome assembly for the cohort; prefer the assembly matching the ARTEMIS reference where available. Do not mix hg19 and hg38 coordinates, or apply annotations from one build to another. If required inputs are unavailable in the chosen build, document the limitation and use a separately versioned compatible representation; avoid silently lifting fragment endpoints or bin boundaries.

Pin reference FASTA/2bit, chromosome sizes, centromere/arm boundaries, gaps, blacklist, mappability masks (if required), ARTEMIS bins, and epigenetic interval annotations. Record download sources, versions and checksums. Check that reference contigs and coordinate conventions agree. Retain sample-level QC (input and retained fragment counts, exclusions by reason, size distributions, MAPQ summary where available, coverage/depth proxies, per-chromosome counts, fraction of invalid/ambiguous reference sequences and zero-count bins).

### A2. Feature families to extract now

| Group | Target representation | Required cached statistics |
|---|---|---|
| B1 coverage | 473 ARTEMIS-style regional features | Raw and GC-adjusted counts, usable lengths/masks, normalization totals |
| B1 size ratios | 473 ARTEMIS-style regional short/long ratios | Separate raw and corrected short and long counts; exact ARTEMIS length rules |
| B1 chromosome arms | 39 autosomal arm features | Raw and corrected arm counts, usable lengths, normalized arm coverage before healthy-reference z-scoring |
| B2 chromatin-state coverage | 420 published features | Counts and correction inputs for exact annotated bins |
| B2 histone-mark coverage | 131 published features | Counts and correction inputs for exact annotated bins |
| Global fragment length | 1-bp histogram, initially 50–350 bp (301 bins) | Integer counts by length plus underflow/overflow and eligible totals |
| Global end motifs | Reference-inferred 4-mer frequencies (256) | Counts of all 256 motifs, valid/invalid endpoint totals |
| Regional motif diversity | 4-mer entropy on 5 Mb bins; additionally 500 kb bins where supported | Regional 256-vector motif counts, valid endpoint totals, exact bin IDs |

Extract regional 4-mer counts at 500 kb resolution during the same motif pass if practical; 5 Mb counts can be aggregated from the fine grid only when boundaries and filters align exactly. Otherwise accumulate both grids. Sparse storage is acceptable; dense arrays of integer counts with compression are also reasonable. If pilot timings or storage show that fine-resolution counts are impractical, retain the 5 Mb representation and document the omission before bulk processing. No genome-wide per-base WPS, TF footprints, higher k-mer orders, or additional speculative modalities in this work package. ARTEMIS repeat k-mer features (786) require actual read sequences and are excluded; do not substitute reference-inferred repeat counts and label them ARTEMIS.

#### Coverage and fragment-size ratios

Implement the published ARTEMIS/Mathios masks, windows, assignment rule and normalization. Compute raw counts and GC-weighted counts independently for short and long fragments, and total counts with the appropriate definition. The usual DELFI ratio is corrected short count divided by corrected long count; the commonly used ranges are approximately 100–150 bp and 151–220 bp, but upstream code determines the exact ranges and endpoint convention. Store numerator and denominator separately; do not bake in a pseudocount or imputation rule without documenting it. Record invalid ratios and why they are invalid. Preserve intermediate pre-normalization values.

GC correction: determine whether the authoritative pipeline weights fragments by GC/length strata, corrects regional counts, or combines both. Reference-inferred GC must be calculated from the matching assembly and the relevant fragment span or window specified by the original method. Cache the necessary per-sample GC/length histograms, expected/reference strata or their reproducible reference inputs, fitted weights, and per-region (including arms and B2 bins) counts stratified by GC/length to the extent required to recompute the selected weighting procedure. Use sparse arrays or compact grouped counts where appropriate. A single corrected count alone is insufficient if later adjustment of GC weights is anticipated. Do not store millions of per-fragment rows as a second copy of FinaleDB. Verify the sufficient-statistic design against the actual upstream correction formula before bulk extraction; if an alternative future correction would require raw fragments, state that boundary explicitly.

#### Chromosome-arm z-scores

Reproduce the upstream arm definitions and normalized coverage construction. Retain pre-z-score values and denominators. The model-ready statistic may be of the form `(arm_coverage - healthy_mean) / healthy_sd`, subject to the upstream implementation. Healthy reference estimation belongs to a separate stage, not to the permanent per-sample extraction output. Save the raw/corrected values even when no healthy controls are available in a study. The reference used for B1 numerical reproduction must be documented separately from the reference used in leakage-safe modeling.

#### Chromatin-state and histone-associated coverage

These are coverage in externally annotated genomic bins, not measured histone marks or methylation. Obtain the exact ARTEMIS 420 state and 131 histone features, including annotation build, bin definitions, GC correction and per-sample scaling. Reproduce when assets are available. If exact assets are missing, report which columns cannot be reproduced rather than inventing replacement annotations. Cache underlying counts and normalization totals so later harmonization is possible.

#### Length distribution and motifs

Store integer length counts, not just frequencies. A different histogram resolution or a short-fragment proportion can then be calculated without reading fragments again. Use the appropriate quality mask for these additional modalities, documenting any differences from B1 filters.

For a half-open fragment `[s,e)` on the reference genome, the two double-stranded 5′ endpoint motifs are `G[s:s+4]` and `reverse_complement(G[e-4:e])`. Confirm the endpoint/orientation convention of the source and FinaleToolkit; count each intended physical end once and exclude ambiguous/out-of-bounds reference motifs. Use an explicit genomic-region assignment convention for regional counts (e.g. each endpoint assigned to its own bin), consistent across samples. Reference-inferred motifs are not actual sequenced motifs. Preserve counts by motif and bin; calculate frequencies, global MDS and regional MDS later from those counts:

`MDS = -sum(p_k log(p_k)) / log(256)`, with `0 log 0 = 0`.

Keep valid endpoint totals so later entropy bias correction and zero-count handling can be implemented without re-extraction. Do not run depth sensitivity experiments in this work package.

### A3. Architecture, execution and caching

Use Python and existing performant tooling (FinaleToolkit, indexed fragment readers, NumPy, interval libraries) where appropriate. Prefer original ARTEMIS code for verified definitions; reuse its reference assets and port narrowly if BAM-dependent code must be adapted. Check numerical equivalence on a small test fixture when porting. Avoid unnecessary reimplementation of working toolkit functions.

- Separate metadata/download, reference preparation, sample extraction, feature assembly, and validation into independently executable stages.
- Stream each fragment file in bounded chunks; combine compatible aggregations in a single traversal where feasible. A necessary extra pass for sample-specific GC weights or indexed specialized functions is acceptable within this one extraction campaign. Do not trade correctness for a forced single-pass design.
- Use a bounded worker pool and configurable CPU, memory, disk and network limits; parallelize independent samples. Avoid unbounded download concurrency or nested thread oversubscription.
- Write each sample's results atomically; record success, checksums, configuration/version hash, runtime, peak resource use and failure reason. Resume from cached completed samples. A change in normalization/reference population should not invalidate per-sample count caches.
- Keep downloaded fragment files until extraction and validation pass, then apply a documented retention policy according to disk budget. Retain metadata, indices/URLs and checksums for reproducibility. Do not delete existing project files.
- Pilot on approximately 5–10 verified Cristiano samples spanning several cancer classes and healthy controls, preferably different depths. Check file schema, dimensions, counts, correctness on synthetic interval boundary tests, wall time, peak RAM, and cache size. Measure extraction throughput and use it to forecast bulk resources. This is a resource/QC pilot, not a depth experiment.

Suggested output layout (adapt to existing repository conventions):

```text
phase2/
  config/                  # pinned references, feature definitions and filters
  metadata/                # full audit, eligible manifest and crosswalk
  references/              # downloaded or linked immutable assets
  cache/<sample_id>/       # versioned counts, GC summaries, QC and provenance
  features/                # assembled matrices and column manifests
  validation/              # B1 matched-patient comparisons
  logs/                    # runtime, failure and restart records
  REPORT_EXTRACTION.md
  REPORT_COHORTS.md
```

Use a compact typed format (e.g. Parquet for tables and compressed NPZ for multidimensional integer arrays), with a sample ID, feature/bin order and assembly manifest. Produce convenient CSV/Parquet model-ready feature matrices as separate derived artifacts. The extraction cache, not a normalized CSV, is the durable source of truth. Verify that each family can be assembled from cache alone after a fresh process starts.

### A4. Reconstruct and validate B1

The original Phase I matrix is `code/cfDNA_Models/Multi_Cancer_TissueOfOrigin/Cohorts/Cristiano_Train.csv` in ARTEMIS (226 specimens, 226 distinct patients), with 985 B1 features: 473 coverage, 473 ratios and 39 arm z-scores. The detection matrix contains 423 samples including 215 healthy controls. The 226 cancer specimens include additional lung-monitoring samples; do not assume that all are available in FinaleDB. Reuse `audit/cristiano_id_map.csv` and the existing patient crosswalk, verify each match and genome build, and report missing/ambiguous matches. Match on validated sample/run and feature IDs, not row order. Healthy controls for arm reference estimation must also be audited.

1. Construct the closest ARTEMIS-compatible B1 matrix from the new extraction cache on the verified overlapping samples. Record every difference in upstream processing, including read trimming, alignment, filters, assembly, GC weighting, masking and reference population.
2. Compare coverage, ratio and arm groups separately: feature-wise Pearson/Spearman correlations across patients, sample-wise profile correlations across aligned features, absolute and normalized RMSE, mean/scale differences, missing values, and scatterplots or residual plots for representative/problematic bins. Handle constant columns explicitly. Compare arm counts before z-scoring as well if upstream values are accessible.
3. Compare classification on reconstructed and published B1 on exactly the same overlapping cancer patients. Reuse Phase I saved patient folds restricted to the overlap when feasible; if class support is inadequate, generate one fixed grouped stratified protocol for both matrices and document it. Use L2 logistic regression and the pinned TabPFN configuration; reuse Phase I tuning rules for L2, with fold-local preprocessing and healthy reference fitting. Report top-1, macro-F1 and top-2 with paired differences. No new model search. Published full-cohort scores are context, not the matched baseline if samples are missing.
4. Optionally test published-to-reconstructed feature transfer as a diagnostic only, with disjoint training and test patients and a compatible reference/scale. Do not treat identical samples represented twice as independent observations.

For numerical reproduction it may be necessary to use the original published reference panel or a full-cohort normalization convention; label that as a reproduction-only artifact. Any predictive validation that estimates a reference, scaling, batch correction or feature selection must not use held-out patients or their labels. Published features may already contain cohort-wide preprocessing that cannot be undone; disclose this limitation.

Acceptance is not an arbitrary accuracy threshold or exact equality. Require correct IDs/bins, expected dimensions where assets exist, sensible QC and normalization, reproducible features, quantified agreement and an explanation of major discrepancies. If agreement is poor, isolate likely causes before recommending the pipeline as a B1 replacement. A useful alternative representation can still be retained with a distinct name. Phase I reference values from `REPORT_EXTENSION.md`: B1 L2 62.6% and TabPFN 67.1% repeated-CV top-1; LOOCV 62.8% and 68.6%, respectively. These are not required targets on a different overlap or protocol.

## 5. Workstream B — Cohort audit and study recommendations

Obtain the full current FinaleDB metadata via its public API or downloadable manifest and inspect original study publications and supplements as necessary. Do not count repository runs as independent patients. This work can proceed while Cristiano samples are downloading and the extraction pilot runs.

### B1. Build a cohort manifest

For every potentially relevant study, establish:

- Study/publication identifiers and links; original sequencing assay and sample source (plasma only for the active cohort).
- Sample/run/participant IDs, duplicate runs, longitudinal draws, overlapping publications and reliable cross-study deduplication where feasible. Do not fabricate patient identifiers; flag unresolved groups and recommend conservative exclusions or grouping.
- Disease labels, harmonized cancer types and subtype mapping, healthy versus benign/inflammatory controls, stage and treatment/timepoint where available. Do not silently equate benign disease with healthy.
- Counts by study × cancer type × control group: runs, specimens and unique patients separately; missing metadata and exclusions.
- Genome build, fragment file URLs/index availability, estimated compressed bytes, fragment count/depth proxies, platform/library prep/collection information when reported; mark unknown fields explicitly.
- Whether healthy calibration/reference patients exist per study, their independence and approximate counts.

Start by investigating Cristiano, Jiang and any other plasma WGS cohorts actually present in FinaleDB; include non-cancer reference cohorts if useful for harmonization. Do not assume that Mathios, Yu, or datasets cited in other papers are included in FinaleDB merely because they were used in other benchmark studies. Verify availability and labels. Produce a study × harmonized label table with patient counts and identify cancer types shared by independent studies. Report any confounding between study and label, including classes that occur in only one study and whether healthy controls bridge batches. Flag repeated specimens and patient overlap before any future split generation.

### B2. Recommend the experimental cohort(s)

Rank concrete study combinations based on verified metadata, class sample sizes, number of independent patients, quality of labels, healthy references, feasible transfer tasks, and download/extraction cost. Make a recommendation for each of these settings:

| Setting | What to recommend |
|---|---|
| Within-study | Cristiano reproduction and any other sufficiently large multiclass cohort |
| Pooled studies | A sensible multiclass patient cohort; flag classes driven primarily by study identity |
| Cross-study | Shared cancer labels and/or shared binary detection task; explicit feasible held-out studies and training label support |
| Healthy-reference harmonization | Studies with suitable independent controls and those requiring a different strategy |

Do not force a multiclass leave-one-study-out benchmark if held-out classes are absent from training. If only a binary cancer/healthy task can be evaluated across studies, say so. Binary detection is a separate optional downstream task, not a substitute for the requested multicancer classification. Do not train a model or apply ComBat during the cohort audit. Include preliminary storage, download and processing estimates using actual manifest sizes and measured pilot throughput. Identify a primary cohort plus optional expansion cohorts; for this lightweight project prioritize well-annotated samples over maximum size.

Once pilot feasibility is established, extract the full set of specified statistics for the recommended eligible cohorts, including controls needed for subsequent harmonization. If storage, access or time makes the full recommendation infeasible, process a justified subset (prioritizing Cristiano validation), record remaining samples and a resumable manifest, and report the blocker rather than silently dropping them.

## 6. Prepare for later batch correction, without performing it now

The cache and feature assembly interface must allow later analysis of no correction, study-specific healthy centering/scaling (including pooled/shrunk variance), and continuous-data ComBat or other appropriate harmonization. Save study/batch metadata, independent healthy-control IDs, raw and corrected count numerators/denominators, pre-reference arm coverage, and relevant technical QC. Retain count-based features separately from normalized continuous features; ComBat-seq is not an automatic choice for ratios, entropy or z-scores.

Do not normalize all patients by study-wide means or fit cross-study harmonization as part of extraction. Any such transformations must be separately configurable and fit within the appropriate future training/reference protocol. Distinguish correction of represented studies from adaptation to unseen studies using an independently defined healthy calibration panel. A study–cancer confounding pattern may be unidentifiable; batch correction cannot be presumed to solve it.

## 7. Deliverables and completion criteria

1. Executable preliminary extraction pipeline, pinned environment/configuration, documented CLI or commands for each stage, and small synthetic correctness tests. Include a minimal reproducibility example for one sample.
2. Versioned reference/feature-definition manifest comparing ARTEMIS and the implemented methods, and clear list of unsupported/approximate features.
3. Complete metadata audit, study × class patient-count tables, verified sample manifest/crosswalk, exclusion and failure logs, and concrete cohort recommendations in `REPORT_COHORTS.md`.
4. Cached sufficient statistics for all processed samples; assembled feature matrices for B1, B2 (where possible), global lengths, 4-mer frequencies and regional motif counts/MDS. Include row/column manifests and sample-level QC. Demonstrate reassembly without raw fragment reads.
5. B1 validation report with matched cohort size, exact feature mapping, per-group agreement, plots, paired classification results and interpretation in `REPORT_EXTRACTION.md`.
6. Resource summary (download sizes, measured throughput, peak memory, disk/cache usage and failures), commands to resume incomplete work, and a short list of unresolved issues to settle before later modeling.

Keep this work focused. The goal is to enter subsequent Phase II experiments with a validated reusable data pipeline, all planned feature statistics already available, and a defensible cohort selection. Do not add model architectures, batch-correction experiments, downsampling/depth sensitivity studies, or extra genomic modalities without a separate request.
