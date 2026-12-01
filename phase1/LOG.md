# Phase I execution log

Resume instructions: `cd phase1 && ../.venv/bin/python -m p1.cli run <EXP>` skips any task whose cache file exists
(`outputs/cache/`, not committed). Collected results in `outputs/results/` are committed.

## 2026-12-01

- 04:35 UTC: environment created (`.venv`, see `requirements.txt`). Hardware: 20 CPU cores, 104 GB RAM, 1× H100 80 GB.
- TabPFN 3.5 (`tabpfn` 10.3.0, checkpoint `tabpfn-v3.5-20260909`) needs a one-time Prior Labs license acceptance
  (`TABPFN_TOKEN`). Not available yet; TabPFN runs are deferred until the token is provided.
- Audit (`outputs/manifests/audit.json`): 226 specimens, 2,322 finite numeric features, 0 constant columns, class counts
  as expected. Patient resolution: 207 specimens via DELFI `sample_reference.csv` (`WGS ID` → `Patient`), 19 lung-monitoring
  specimens via ARTEMIS `data/Lung_Monitoring/dynamics.csv` (`sample` → `Patient`). 226 distinct patients, labels consistent,
  no disagreement with `audit/cristiano_id_map.csv`. CGPLPA95 has two FinaleDB runs but one ARTEMIS specimen (PGDX17740P).
  All groups are singletons, so patient-balanced metrics equal specimen-level metrics.
- Feature manifest: cov 473, ratio 473, zscore 39, states 420, histone 131 (H3K*/H4K* columns), repeat 786 (exactly the
  `Expected.csv` families with total_kmers > 1000). B1 985 ⊂ B2 1,536 ⊂ B3 2,322. Epi features (states/histone) are
  GC-corrected fragment coverage in 1 Mb bins chosen from external annotations (`ARTEMIS_Pipeline/05_epi_pipeline`), so the
  B2 "reasonably inferred" assignment is consistent with the code; no change to the working partition.
- Splits: 25 outer partitions verified (no patient leakage, all 7 classes in every train/test, every specimen tested once per
  repeat, every outer training set supports 3 grouped inner folds with all classes). Learning-curve subsets: all classes present
  at every fraction.
- 05:15 UTC: smoke test on outer fold 0 OK for all CPU models (top-1 0.54–0.63, majority 0.24). Per-task cost: CatBoost >8 min, XGBoost ~5 min, RF ~1.5 min, MLP ~45 s, others seconds. Launched A+B (CPU models, 18 single-thread workers); log in outputs/logs/run_AB.log.
- 05:35 UTC: TabPFN license token provided (stored in ~/.tabpfn/token, not in the repo). Pinned checkpoint
  `tabpfn-v3.5-20260909.safetensors` (tabpfn 10.3.0, `ModelVersion.V3_5`); checkpoint limits 20,000 features / 160 classes,
  so raw 2,322-feature input is supported. Ensemble count pinned to 8 (the package's `auto` value at this data size).
  TabPFN runs on the H100 (~4 s per task) alongside the CPU pool.
- 06:30 UTC: TabPFN A, B, C2 complete (175 tasks, 0 failures); C1 running. A: top-1 66.6 ± 1.3, macro-F1 65.1 ± 1.4.
  Published references reproduced from shipped LOO scores: ARTEMIS_DELFI_raw_Ensemble 65.9% top-1 / 80.1% top-2 (all 226),
  Mathios_DELFI 62.8%, ARTEMIS_Ensemble 57.1%.
- CatBoost is the bottleneck: ~65–70 min per tuned outer task (12 candidates × 3 inner fits + refit, library-default
  boosting on CPU, one thread). All 20 cores are saturated by single-threaded fits (no oversubscription), so no
  parallelism overhead to remove. Projected A+B completion ≈ 11:00–11:30 UTC, then C1/C2 (~1 h). No protocol change.
- 09:43 UTC: A+B CPU run finished (544 tasks, 16,109 s, 0 failures). C2 for all models finished (900 tasks, 0 failures,
  SVM calibration feasible in every learning-curve subset). C1 running. MLP raises the expected ConvergenceWarning at the fixed
  300-epoch budget in every fit (recorded, no retry by design). No logistic-regression retries were needed.
  Observation (not acted on): SVM selects the grid corner C=100, gamma=0.1×scale in 22/25 A folds.
- 09:50 UTC: C1 finished (800 tasks, 0 failures; no PCA dimension exceeded min(n_train−1, p)). All 2,325 tasks ok.
  `collect` + `report` regenerated; C1 − A paired differences added. Lung recall checked by specimen source (no difference
  between the 12 Cristiano and 19 lung-monitoring specimens). REPORT.md written. Phase I complete.

## Extension (`../phase1_fragmentomics_extension.md`), 2026-12-01

Code: `p1/kernels.py` (KRR/KLR), `p1/extension.py` (E1–E4 task lists, E4 shortlist), `p1/analysis.py` (comparisons, E5, E6),
`p1/report_ext.py`; config section `extension`. Outputs under `outputs/extension/` (cache gitignored); Phase I results untouched.
Commands (from `phase1/`): `python -m p1.cli run E1 E2 E3`, `ext-collect`, `ext-select` (writes `outputs/extension/manifests/E4_shortlist.json`),
`run E4`, `ext-collect`, `ext-analyze`, `ext-report`.

- 14:05 UTC: verified sklearn 1.9 `LogisticRegression` uses the summed loss (gradient of mean CE + λ/2‖W‖² vanishes at the
  solution with C = 1/(nλ)); tests added: KRR equals `KernelRidge(kernel='precomputed')`, linear-kernel KLR equals L2 logistic
  regression on X/√p, grid sizes 30/6/7/35/35/77.
- Protocol notes: extension grids are complete (reference first for the SVMs, Cartesian order otherwise; ties → first).
  KRR solves (K + λI)A = Y via the training-Gram eigendecomposition (shared across λ). Macro OvR AUROC is now computed as
  the mean of per-class binary AUROCs (identical for probabilities; needed for KRR raw scores). PCA feasibility is checked on the
  smallest set PCA is fitted to (inner training sets when tuned).
- 14:10 UTC: E1 (150), E2 (600), E3 (500) tasks done in ~6 min total, 0 failures, 0 convergence retries, no negative-eigenvalue flags.
  Infeasible: L2 on B3 ordinary PCA-125 (inner training sets have 119–120 patients) → reported unavailable, not reduced.
  TabPFN on B3 PCA-125 (outer training, 180 patients) is feasible.
- Linear SVM: all six C values give identical inner predictions in every fold (separable standardized data) → ties, reference
  C=1. Expanded RBF SVM: ties in 72–84% of folds; selections spread over C 100–10,000, γ-mult 0.001–0.1 (0.001 = grid edge in 16–28%).
  KLR selects the smallest λ (1e-5) in 64–100% of folds and KRR-Laplacian the smallest λ (1e-4) in 72–84%: boundary hits,
  reported, grids not expanded (per spec).
- 14:25 UTC: E4 shortlist saved before LOOCV (rule: repeated-CV macro-F1, top-1 tie break, SVM/kernel per feature set):
  L2 B1/B3, EN B3, TabPFN B1/B3, MLP B3, RBF SVM (expanded) B1/B3, KLR inner-selected B1, KRR RBF B3, TabPFN B3 PCA-125.
  ID check before LOO: patient map equals the audited one, 226 distinct patients. E4 launched (2,486 tasks; seed 20000 + index).
- 15:50 UTC: E4 done (CPU 1,808 tasks in 76 min, GPU 678 TabPFN tasks in 40 min), 0 failures. LOO top-1: TabPFN B1 68.6,
  L2 B1 62.8 (= published DELFI-only), KLR B1 63.7, L2 B3 69.0, EN B3 69.5, MLP B3 72.1, TabPFN B3 PCA-125 65.5.
  Report fixes: E3 explained variance now taken from either model (PCA identical to 1e-15), so B3 PCA-125 is included; tuning
  heatmap normalized per condition (E4 has 226 folds); LOO ensemble rows printed without "± nan".
- `REPORT_EXTENSION.md` written. Extension complete; per spec, no further search rounds.
