## 1. Run four benchmarks

| Run | Samples and task | Inputs | Evaluation |
|---|---|---|---|
| **Cristiano, full-depth FinaleDB** | The 222 FinaleDB specimens matched to the ARTEMIS tissue-of-origin cohort, seven cancer classes | All **1,536 reconstructed B2 columns** from Phase II, including 5 Mb coverage, short/long ratios, chromosome-arm z-scores, and chromatin-state and histone coverage | Reuse the saved Phase I 5 × 5 outer folds, restricted to the 222 matched patients |
| **Cristiano, downsampled FinaleDB** | The exact same 222 specimens and labels | Re-extract the **same 1,536 columns** after thinning fragment files to roughly **1.6 million fragments per specimen**, the median in the local Adalsteinsson manifest | Same folds and model settings as full depth. Use three predetermined thinning seeds and report their variation within this run |
| **TEANA/Bie** | Bie cancer specimens, seven cancer classes | All **96 released columns**, including the 80 fragmentomic and 16 methylation features | Use the released Bie test list. Train and tune on the remaining cancer specimens, then score the held-out cancers |
| **Adalsteinsson, real ULP-WGS** | Metastatic breast vs prostate cancer | Reconstruct the same **1,536-column B2 schema** from FinaleDB. Use the same fixed external healthy panel for arm z-scores across all FinaleDB runs | Recover the patient-to-draw mapping first. Use one prespecified draw per patient for the primary analysis and stratified patient-level 5 × 5 CV |

For downsampling, select fragments uniformly without replacement **before** feature extraction. Retain all fragments in specimens already below target and log their counts. Recompute GC correction, normalization, ratios, and coverage from the thinned data. Use the existing full-depth Phase II cache where its extraction settings match. Fix the treatment of sparse bins and undefined ratios before scoring, and apply it to both depth conditions.

For Adalsteinsson, verify run-to-patient and draw mappings against source metadata before creating folds. The local manifest has 1,508 runs and uses sample names as a fallback for patient IDs. Once mapped, check how well depth and tumor fraction alone distinguish the classes where metadata permit. That will help interpret performance in this metastatic cohort.

## 2. Use the same model roster and inputs

- **Reference:** majority class.
- **Linear and kernel:** L2 logistic regression, elastic-net logistic regression, linear SVM, RBF SVM, kernel ridge regression, and kernel logistic regression. Use the existing Phase I grids and select kernel variants inside training folds.
- **Trees and neural nets:** random forest, XGBoost, and MLP.
- **Foundation models:** pinned TabPFN-3.5, plus frozen Phase III nanoTabPFN checkpoints for the generic SCM prior, 100k and 500k latent priors, and focused seven-class prior. Include the five-PFN ensemble and its equal-weight blend with L2 logistic regression. CatBoost is excluded.

Give every model the same eligible patients and the full feature matrix for each run. Use a shared fold-local policy for missing values and scaling. Fit PCA only on training rows where the model needs it, using all input columns. Prespecify the PCA dimensions and use the same rule for both Cristiano conditions. Tune conventional models and any allowed PCA choices in the inner folds using macro-F1, with accuracy as the primary reported outcome.

Use a common train-scaled PCA representation for the custom PFNs across these datasets. Label the five-member ensembles as **adapted Phase III ensembles**, since the original ensemble used healthy-referenced PCA. Freeze the checkpoint roster before scoring. Where a fold exceeds the PFN’s pretraining context range, distribute all labelled training cases across deterministic stratified context blocks and average the probabilities. Report Adalsteinsson as a binary transfer test, since the frozen priors were pretrained on tasks with three to seven classes, or exactly seven for the focused checkpoint.

## 3. Report the comparisons that answer the experiment

- **Depth effect:** for each model, report full-depth and downsampled Cristiano accuracy and the paired difference on the same held-out patients. Use a patient-level bootstrap interval and show variability across thinning seeds. Treat the reconstructed full-depth run as the primary baseline. Published ARTEMIS scores can sit alongside it as context.
- **Model performance:** save per-patient probabilities and report top-1 accuracy, macro-F1, balanced accuracy, log loss, and per-class recall. Include top-2 accuracy for the seven-class tasks and ROC AUC for Adalsteinsson.
- **Bie reference:** fit a TEANA-Top-style one-vs-rest GBM on the same 96 columns and split as the other models. Cite the original THEMIS localization result as context because it used different features and a detection-filtered test subset.
- **Deliverables:** one results table per run, one paired Cristiano depth table, and saved predictions, split assignments, feature manifests, model settings, thinning seeds, and QC counts.

Run **full-depth Cristiano first** to verify the shared benchmark harness, then reuse it for the paired downsampled run. Bie can run as soon as the released matrix and test IDs are joined. Adalsteinsson scoring starts once the patient mapping is verified.
