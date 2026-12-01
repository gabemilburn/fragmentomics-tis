# Feature-definition manifest (ARTEMIS/Mathios authority vs this implementation)

## Pinned upstream sources

| Source | Version | Files used |
|---|---|---|
| ARTEMIS repo `cancer-genomics/artemis2024` | commit `826232fa547be1cc1b108b9ef44db9e336f7bba1` (= Zenodo 10627372 `artemis2024.zip`, md5 `81d2bb6b…`) | `code/ARTEMIS_Pipeline/05_epi_pipeline/x1_bin_corrected.r`, `x2_aggregate_matrix.r`, `data/Epi_Reference_Bins.csv`, `code/cfDNA_Models/Multi_Cancer_{TissueOfOrigin,Detection}/Cohorts/Cristiano_Train.csv` |
| Mathios/LUCAS workflow | Zenodo 10627372 `reproduce_lucas_wflow.zip` (md5 `e9b6dbd3…`) | `code/preprocessing/01-bed_to_granges.r`, `02-gc_counts.r`, `03-bin_corrected.r`, `04-getZscores.r`, `05-getCoverage.r`, `bins_5mb.csv`; `code/PlasmaTools.lucas/R/functions.R`, `aneuploidy_zscores_pascores.R` |
| `cancer-genomics/PlasmaToolsHiseq.hg19` | commit `a267dce1efaeafca1619fe788476797e3a8c133e` | `data-derived/target55.csv` (GC target, "hi" platform), `refbins54.csv` (healthy arm reference panel) |
| UCSC hg19 | `hg19.fa.gz` md5 `806c02398f5ac5da8ffd6da2d1d5d1a9` (verified), `hg19.chrom.sizes` | GC and reference 4-mers |

Asset checksums: `config/asset_manifest.json`; genome: `config/genome_manifest.json`.

## Upstream rules (verified in code) and implementation

| Item | Upstream (file:line) | Implemented | Status |
|---|---|---|---|
| Coordinates | BED 0-based start -> GRanges start+1, end kept (`01-bed_to_granges.r:34`) | FinaleDB `start` is 0-based, `end` exclusive (mode end-start = 166 = Picard median) | exact |
| MAPQ | `mapq >= 30` (`01-bed_to_granges.r:34`) | FinaleDB fragment `mapq >= 30` | same rule; MAPQ semantics depend on FinaleDB's aligner (bwa mem, b37 contigs) |
| Width cap | `width < 1000` (`01-bed_to_granges.r:43`) | `width <= 999` | exact |
| Chromosomes | chr1-22, X (`03-bin_corrected.r`, `keepSeqlevels`) | chr1-22, X | exact |
| Blacklist | `filters.hg19` overlap removal is computed into `fragdt` but then discarded: `fragdt <- gcCorrectTarget(fragments, target)` (`03-bin_corrected.r:69`, `x1_bin_corrected.r:61`) | not applied (matches effective upstream behaviour) | exact w.r.t. code as published |
| Fragment GC | count of C/G reference bases in the fragment / width (`01-bed_to_granges.r`, cytosine lookup), rounded `round(gc, 2)` | `cum[e]-cum[s]` over hg19 C/G (case-insensitive; N = non-GC), R>=4 `round` emulated | exact up to R double rounding emulation |
| GC weights | per chr x GC%: `w = target/n`, `n` = sample fragments of all widths, strata 0.20-0.80; fragments in strata with no target are **dropped** (`functions.R:31-58`) | `assemble.gc_weights`, `region_counts` from cached `n_cgw` and region x length x GC counts | exact |
| GC target | `target55` = median per chr x GC count over 55 healthy LUCAS HiSeq samples, widths 100-220 (`02-gc_counts.r:25`, `weights_hiseq55.r`) | same file | exact; target choice for Cristiano assumed "hi" |
| Bin assignment | `foverlaps(type="within")`: fragment entirely inside the bin (closed 1-based) (`functions.R:68`) | `BinIndex` (half-open equivalent), overlapping epi bins handled by layers | exact |
| Length classes | short `100 <= w <= 150`, long `151 <= w <= 250` (`functions.R:70-73`) | cached classes [1,99], [100,150], [151,220], [221,250], [251,999] | exact (long = 151-220 + 221-250) |
| 5 Mb bins | `bins_5mb.csv` filtered `map >= 0.90 & gc >= 0.30` (`03-bin_corrected.r:48`), chrX dropped -> 473; `cov_k`/`ratio_k` = k-th kept autosomal bin in genome order | all 532 bins cached; features from the 473 | exact |
| `cov_` | `scale(short.cor + long.cor)` per sample over the 473 bins (`05-getCoverage.r:31`) | same (ddof=1) | exact |
| `ratio_` | `scale(short.cor / long.cor)` per sample (`05-getCoverage.r:23`) | same; numerator/denominator cached separately | exact |
| `zscore_` | raw `cov = short + long` per bin; `log2(cov * w/(w - filtered.bases) + 1)`; LOESS on bin GC (span 0.75, degree 2, two-stage, top 1% and zeros excluded from fit); subtract; centre on sample median; arm mean; centre arm means; z vs healthy panel mean/sd (`04-getZscores.r`, `aneuploidy_zscores_pascores.R:15-120`) | `assemble.arm_means` (skmisc loess = netlib loess as in R), pre-z arm means cached; references: `ref54` (published LUCAS panel) and Cristiano FinaleDB healthy (LOO for panel members, `.loo.zscore`) | exact construction; reference panel for the published Cristiano matrix is not documented -> both computed |
| Epi bins (B2) | `Epi_Reference_Bins.csv` (559 x 1 Mb, GM12878 ENCODE histone peaks + chromatin-state groups), filtered map/gc -> 551; numbered 1..551 in genome order; feature `<ref>_<k>` = `scale(short.cor + long.cor)` by (id, size) over all 551 (`x2_aggregate_matrix.r:16`) | same; names reproduce all 551 published columns exactly | exact |
| Repeat k-mers (786) | need read sequence | not extracted | unsupported (by design) |

## Additional families (not ARTEMIS; same retained-fragment filter as B1)

| Family | Definition | Cached |
|---|---|---|
| Fragment length | 1-bp counts of retained fragments, widths 1-999 (features: 50-350 + under/overflow) | `n_cgw` [chr, GC%, width] |
| Global end motifs | reference 4-mers: forward 5' end `G[s:s+4]`, reverse 5' end `revcomp(G[e-4:e])`, each physical end once; non-ACGT or out-of-bounds excluded and counted | `motif` [fine bin, 256] + `motif_invalid` |
| Regional MDS | `-sum p log p / log 256` per region from 4-mer counts; forward end binned at `s`, reverse end at `e-1`; 500 kb grid aligned at 0 per chromosome, 5 Mb = sum of 10 fine bins (exact) | `motif` [6087 x 256] |

Reference-inferred motifs are not sequenced read motifs (FinaleDB has no sequence); soft-clipping and mismatches at read starts are not visible.

## Known processing differences vs the published Cristiano matrix

1. Alignment: FinaleDB (bwa mem, b37 contig names, FinaleDB pipeline filters/duplicate removal) vs JHU pipeline; Cristiano FinaleDB files contain no fragments < 99 bp (no effect on short >= 100 bp).
2. GC target: `target55` assumed (HiSeq). The common per-bin `cov_` offset (see validation) correlates with bin GC/mappability.
3. Arm reference panel unknown for the published values (ref54 vs Cristiano healthy).
4. Published features are per-sample standardized (no cohort-wide preprocessing in cov_/ratio_/epi); zscore_ includes the panel.
