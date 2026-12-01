# Phase II extraction — running log

Spec: `../phase2_fragmentomics_extraction_plan.md`. Started 2026-12-01 21:02 UTC (budget ~8 h).
Run everything from `phase2/` with `../.venv/bin/python -m p2.cli <stage>`.

## Resume

```bash
cd phase2
../.venv/bin/python -m p2.cli extract --set selected --workers 14   # skips cached samples (cache/<entry>/meta.json)
tail -f logs/bulk.log; wc -l logs/extraction_log.jsonl
```
Large data outside git: fragments `/home/ubuntu/fragmentomics/data/p2frag` (deleted after extraction),
genome arrays `/home/ubuntu/fragmentomics/data/p2ref`, per-sample cache `phase2/cache/` (gitignored, ~2.6 MB/sample).

## Timeline

- 21:02 Read plan, ARTEMIS `05_epi_pipeline`, LUCAS workflow `code/preprocessing` + `PlasmaTools.lucas`, cloned
  `PlasmaToolsHiseq.hg19` (a267dce) for `target55` and `refbins54`.
- 21:06 FinaleDB API: only 8 publications / 2,579 runs. Selected plasma WGS: Cristiano (540), Jiang (225),
  Snyder (60), Sun (31) = 856 runs, 789 patients, 261 GB. Excluded Adalsteinsson (ULP-WGS), Burnham (urine),
  Rabinowitz (NIPT).
- 21:09 hg19 FASTA (md5 verified) -> code/GC-cumsum arrays.
- 21:12 Fragment schema: chrom (no chr), 0-based start, exclusive end, mapq, strand; mode width 166 = Picard;
  Cristiano files contain no fragments < 99 bp.
- 21:15 Pilot (10 Cristiano: 7 classes + 3 healthy), 77 s wall incl. download, ~0.5 s per M fragments per worker,
  2.6 MB cache/sample. vs published ARTEMIS: ratio profile r 0.92-0.99, epi 0.84-0.90, cov 0.62-0.79;
  cov residual is a common bin offset (corr with bin GC -0.67): after removing it profile r >= 0.99, feature-wise r ~0.95.
  End-motif top CCCA (confirms orientation/coordinates).
- 21:17 Bulk extraction launched (`logs/bulk.log`).
