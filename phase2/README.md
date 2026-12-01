# Phase II — FinaleDB extraction pipeline

Package `p2` (run from `phase2/` with the shared venv `../.venv`; extra deps in `requirements.txt`).
Configuration: `config.yaml` (paths, filters, length classes, motif grid, workers). Feature definitions and
upstream provenance: `config/feature_definitions.md`.

| Stage | Command | Output |
|---|---|---|
| Metadata | `python -m p2.cli meta` | `metadata/finaledb_seqruns.jsonl`, `finaledb_runs.csv` (all 2,579 runs + S3 sizes) |
| Cohorts | `python -m p2.cli cohorts` | `metadata/manifest.csv` (labels, patients, crosswalk, selection), study x label tables |
| Reference | `python -m p2.cli reference` | hg19 code/GC-cumsum arrays (`$ref_dir/genome`), `config/*manifest.json`, bin tables |
| Extract | `python -m p2.cli extract --set selected --workers 14` | `cache/<entry>/{stats.npz,meta.json}`; `logs/extraction_log.jsonl` |
| Assemble | `python -m p2.cli assemble` | `features/*.parquet` (+ `features/large/`, gitignored), `features/rows.csv` |
| Validate | `python -m p2.cli validate` | `validation/agreement_*.csv`, plots |
| Classify | `python -m p2.cli classify` | `validation/classification_*.csv` (Phase I folds, L2 + TabPFN) |

`extract` is resumable: a sample is skipped when `cache/<entry>/meta.json` exists with the current config hash
(filters, length classes, motif grid, asset checksums, extractor version). Normalisation, GC target and reference
panels are applied only at assembly, so changing them never invalidates the cache. Fragment files are downloaded
to `paths.frag_dir`, extracted, and deleted (`extract.keep_fragments: false`); URL, byte size and md5 of every
fragment file are kept in `meta.json`.

## One-sample example

```bash
cd phase2
../.venv/bin/python -m p2.cli extract --set EE87786 --keep      # download + extract one Cristiano sample (~25 s)
../.venv/bin/python -c "
from p2 import assemble as A
s = A.b1_sample('EE87786')                                       # cov_/ratio_ (473 each), arm means, 551 epi bins
z = A.zscores(s['arm'].to_frame().T, A.ref54_arm_stats())        # arm z-scores vs the published ref54 panel
print(s['cov'].head(), z.iloc[0, :5])"
```

## Cache layout (`cache/<entry>/stats.npz`, uint32 counts)

| Array | Shape | Content |
|---|---|---|
| `n_cgw` | 23 x 101 x 1000 | retained fragments by chromosome x GC% x width (GC weights, length histograms) |
| `delfi` | 532 x 5 x 101 | fragments within each Mathios 5 Mb bin by length class x GC% |
| `epi` | 559 x 5 x 101 | same for ARTEMIS epigenetic bins |
| `motif` | 6087 x 256 | reference 4-mer end motifs per 500 kb bin |
| `motif_invalid`, `mapq_hist` | 2 x 2, 256 | invalid endpoints by end/reason; MAPQ histogram |

Length classes: [1,99], [100,150], [151,220], [221,250], [251,999] bp.

Tests: `../.venv/bin/python -m pytest -q` (GC rounding, bin boundaries/overlaps, motif orientation, GC-weight dropping, length endpoints).
