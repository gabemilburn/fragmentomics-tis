# ARTEMIS — Specialized Tabular Foundation Model Development

## 1. Objective

Develop a lightweight tabular foundation model specialized for high-dimensional fragmentomics classification, starting from nanoTabPFN.

The primary objective is to maximize seven-class tissue-of-origin classification accuracy on the original published ARTEMIS–DELFI dataset (226 patients, 2,322 features).

**Aim for 75% top-1 accuracy under the existing repeated cross-validation protocol.** This is an aspirational target, not a guarantee or a mandatory stopping condition.

This is an exploratory, performance-oriented research project. Unlike the previous experiments, you have substantial freedom to design experiments, investigate promising directions, modify the training pipeline, and allocate computational resources adaptively.

Do not restrict yourself to the suggested priors or architectures below.

## 2. Existing project context

Read the existing experimental plans, `REPORT.md`, `REPORT_EXTENSION.md`, and relevant implementation files before starting.

Use the original published ARTEMIS feature matrices, not the reconstructed FinaleDB features.

The primary feature representation is B3, containing all 2,322 features:

| Modality | Features |
|---|---:|
| Regional coverage | 473 |
| Regional fragment-size ratios | 473 |
| Chromosome-arm z-scores | 39 |
| Chromatin-state coverage | 420 |
| Histone-associated coverage | 131 |
| Repeat k-mer features | 786 |

Relevant existing results:

| Model | Repeated CV top-1 |
|---|---:|
| L2 logistic regression | 68.3% |
| Elastic-net logistic regression | 68.4% |
| Gaussian kernel ridge regression | 68.8% |
| MLP | 67.5% |
| TabPFN-3.5, unreduced | 66.6% |
| TabPFN-3.5, PCA-125 | 69.3% |

The best previous LOOCV result was 72.1% using the MLP. This is not directly comparable to repeated-CV performance.

The earlier experiments suggest that regularized linear models, smooth nonlinear classifiers, and TabPFN perform well on this dataset. Tree-based models perform relatively poorly. These findings may inform prior development but should not be treated as established explanations of the data's statistical structure.

## 3. Starting resources

Investigate and use the following resources:

- nanoTabPFN repository: https://github.com/automl/nanoTabPFN
- nanoTabPFN paper: https://arxiv.org/abs/2511.03634
- TFM-Playground: https://github.com/automl/TFM-Playground
- TabPFN-Wide: https://arxiv.org/abs/2510.06162
- TabPFN: https://github.com/PriorLabs/TabPFN

Inspect the current implementations, available checkpoints, training interfaces, licenses, and prior generation utilities.

Reuse existing implementations where sensible. Do not unnecessarily implement an entire foundation model framework from scratch.

You may investigate additional papers and repositories if relevant to improving performance.

## 4. Experiment A — Establish nanoTabPFN baselines

Begin by benchmarking nanoTabPFN on the ARTEMIS dataset.

### A1. Existing pretrained model

If suitable pretrained checkpoints are available, evaluate them without additional pretraining.

Check whether their supported class counts, feature dimensions, and context lengths are appropriate. Do not silently use a checkpoint outside its supported capabilities.

### A2. Generic-prior pretraining

Train nanoTabPFN using an existing generic synthetic prior, adapting the task dimensions to the downstream classification problem where necessary.

This establishes a baseline against which specialized priors can be compared.

### A3. Feature representations

Initially investigate:

- B3 unreduced.
- B3 ordinary PCA with 25, 50, 100 and 125 components.
- B3 modality-wise PCA, using the previous experimental configuration.
- B1 unreduced, as a secondary comparison.

You may investigate additional dimensionalities and preprocessing strategies if warranted.

Use the existing full TabPFN-3.5 results as reference baselines. Reproduce relevant results if evaluation differences require it.

Record model parameter count, training time, peak GPU memory, inference time, synthetic tasks seen, and downstream performance.

## 5. Experiment B — Design and investigate specialized priors

The main research task is to design synthetic pretraining distributions that produce learning problems resembling high-dimensional fragmentomics classification.

Develop and investigate at least six meaningfully distinct prior configurations. You have freedom to choose, modify, combine or reject priors.

Suggested starting directions follow.

### B1. High-dimensional latent-factor prior

Generate correlated observations through low-dimensional latent variables, with randomized loading matrices, latent dimensions, covariance spectra and measurement noise.

Generate classification targets using dense or sparse linear functions, quadratic functions, smooth nonlinear functions, or mixtures thereof.

Investigate whether explicitly training on high-dimensional, low-sample-size problems improves performance over generic pretraining.

### B2. Empirical covariance prior

Estimate the statistical structure of real fragmentomic features using regularized covariance estimation, factor analysis, probabilistic PCA, or another justified approach.

Generate synthetic datasets with similar correlation structure, effective rank, marginal distributions and feature redundancy.

Randomize the fitted structure sufficiently to produce diverse learning problems rather than repeatedly approximating a single fixed dataset.

### B3. Class-conditional generative prior

Model class-conditional feature distributions using hierarchical Gaussian mixtures, regularized discriminant models, latent factors, or other appropriate generative methods.

Randomize class means, within-class covariance, class overlap, prevalence and heterogeneity across synthetic tasks.

Investigate whether incorporating supervised information from the training cohort improves the learned prediction procedure.

### B4. Biologically motivated fragmentomics prior

Consider generative models incorporating:

- Healthy cfDNA background.
- Cancer-type-specific fragmentation patterns.
- Variable tumor fraction.
- Copy-number-associated coverage changes.
- Spatially correlated genomic measurements.
- Modality-specific measurement noise.
- Shared latent biological signals across modalities.

Use simplified models when necessary. Do not claim that simulated biological mechanisms are realistic without justification.

### B5. Real-data artificial-task prior

Construct synthetic classification tasks using actual fragmentomic feature vectors.

Potential approaches include:

- Predicting discretized held-out features.
- Predicting discretized random projections.
- Predicting nonlinear functions of latent features.
- Predicting one fragmentomic modality from other modalities.

Avoid trivial artificial tasks caused by duplicated or nearly identical predictors.

### B6. Hybrid priors

Combine promising prior families with generic synthetic learning tasks.

Investigate different mixture weights and, if appropriate, curricula that transition from generic tasks toward more specialized problems.

### B7. Additional agent-designed priors

You are encouraged to develop additional prior families motivated by the observed results or relevant literature.

For every prior, document:

- The mathematical data-generating mechanism.
- Which statistical properties it is intended to reproduce.
- How its parameters are randomized.
- Whether it uses actual ARTEMIS observations or labels.
- Why it may improve downstream classification.

The primary objective is predictive performance, not demonstrating that any particular prior is biologically correct.

## 6. Training strategy — Rapid iterative experimentation

Use short training runs to screen ideas before allocating significant computational resources.

A suggested workflow is:

1. Implement and validate a candidate prior.
2. Inspect generated datasets and ensure classification tasks are nontrivial.
3. Conduct a short training run.
4. Evaluate downstream performance on the development protocol.
5. Identify promising checkpoints, configurations and failure modes.
6. Modify promising approaches and discontinue unpromising ones.
7. Extend training for the strongest candidates.
8. Evaluate finalists using the full repeated-CV protocol.

Initially target approximately 10,000–100,000 synthetic tasks per candidate, or a few minutes of GPU training where feasible.

Save intermediate checkpoints to measure the relationship between pretraining duration and downstream performance. Longer runs of 100,000–1,000,000 or more tasks are encouraged when early results justify them.

Do not assume that lower synthetic validation loss necessarily produces higher ARTEMIS accuracy.

You may use adaptive resource allocation, successive halving, randomized search, Bayesian optimization, or manually directed experimentation.

Maintain a running leaderboard and experiment log.

## 7. Architecture and optimization freedom

Start with nanoTabPFN and establish useful baselines before substantially modifying the architecture.

Potential improvements include:

- Different transformer depths and embedding dimensions.
- Different attention mechanisms.
- Patient-level rather than full feature-level tokenization.
- Learned low-dimensional feature encoders.
- Modality-specific encoders.
- Modality dropout.
- Residual connections and normalization changes.
- Alternative pretraining objectives.
- Continued pretraining from accessible pretrained checkpoints.
- Ensembling independently trained lightweight models.

A reasonable initial custom architecture has 1–3 transformer layers, embedding width 64–128, and four attention heads.

You are not required to use this architecture.

Investigate optimizer settings, learning-rate schedules, batch sizes, feature preprocessing, context/query lengths, class imbalance, synthetic label noise, and training task complexity where useful.

The model should remain relatively lightweight. Prefer architectures under approximately five million parameters initially, but larger models are permitted if clearly justified by results.

Report both performance and computational cost. Do not increase model size indiscriminately.

## 8. Evaluation and hill-climbing protocol

### Primary evaluation

Reuse the original saved patient-grouped, five-repeat, five-fold cross-validation partitions.

The primary optimization metric is top-1 accuracy.

Also report:

- Macro-F1.
- Top-2 accuracy.
- Balanced accuracy.
- Multiclass AUROC.
- Log loss.
- Brier score.
- Per-class recall and confusion matrices.

Use identical evaluation partitions when comparing model configurations.

### Development screening

For rapid experimentation, select one existing five-fold repeat as the development protocol.

For each outer training partition, use an internal validation split or inner cross-validation for selecting priors, architecture configurations and checkpoints that depend on the ARTEMIS data.

Do not repeatedly run all 25 outer folds for every exploratory idea.

After selecting promising configurations, evaluate them on the full repeated-CV protocol.

Because the cohort has already been extensively examined, regard all results as exploratory. The additional CV repeats are not independent external validation.

### Leakage restrictions

This is a performance-oriented project, but evaluation integrity remains essential.

- Any prior estimated using ARTEMIS cancer observations must be estimated independently within the appropriate training partition.
- Any prior estimated using cancer labels must exclude held-out patients and their labels.
- PCA, covariance estimation, feature selection, normalization and related learned transformations must be training-local.
- During inner validation, learned prior parameters and preprocessing must exclude the inner validation patients as well.
- Checkpoint selection and early stopping must not use the outer held-out patients.
- Synthetic tasks generated from real observations inherit the information contained in those observations. Generating new synthetic samples does not eliminate leakage.

Independent healthy reference samples or independent external datasets may be used for estimating shared priors, provided they do not contain the evaluation patients.

Generic or independently specified synthetic priors may be pretrained once and reused across evaluation folds.

Do not reuse a checkpoint pretrained on all ARTEMIS patients for ordinary inductive cross-validation.

### LOOCV

LOOCV is optional for the strongest final configurations if computationally reasonable.

Do not prioritize LOOCV over developing a competitive model under repeated CV.

## 9. Performance improvements beyond pretraining

Once promising pretrained models exist, investigate inference-time improvements if useful.

Potential directions include:

- Ensembles across independently pretrained models.
- Ensembles across different priors.
- Feature-subset ensembles.
- Ensembles across different PCA representations.
- Label permutation ensembles.
- Context subsampling.
- Probability calibration.
- Combining predictions with logistic regression, kernel regression or full TabPFN.

Report standalone custom PFN performance separately from ensemble performance.

If an ensemble reaches the target but the custom PFN does not, make this distinction explicit.

Any learned ensemble weights or calibration parameters must be selected within training partitions.

## 10. Computational resources

Use the existing H100 machine and available CPU resources.

The initial suggested budget is 20 GPU-hours, with an additional 20 GPU-hours available if results show sufficient promise. These are planning budgets rather than hard requirements to consume resources.

Prioritize:

- Efficient batched synthetic task generation.
- Mixed-precision training.
- Avoiding unnecessary disk writes.
- Small, reusable checkpoints.
- Parallel CPU-side prior generation.
- Resumable training and evaluation.
- Profiling before expensive experiments.

Prefer generating synthetic tasks on demand or caching compact task batches rather than storing millions of full high-dimensional synthetic datasets.

Record actual GPU-hours and distinguish per-run training costs from the total costs of fold-specific training.

Do not acquire additional paid computing resources without permission.

## 11. Adaptive research decisions

You are encouraged to make independent research decisions during this project.

If an approach performs poorly, diagnose potential causes and move on rather than spending excessive resources reproducing failures.

If an approach performs particularly well, investigate variations around it.

Use the existing benchmark results, literature, synthetic validation and downstream development results to motivate your decisions.

Maintain a balance between trying substantially different ideas and refining the best-performing approaches.

Do not fabricate explanations for results. Clearly distinguish observed findings, hypotheses, and conclusions.

Do not modify previous Phase I or Phase II outputs.

## 12. Deliverables

Create a separate project directory for all new work.

Produce:

1. **Training and evaluation code:** reproducible scripts for model pretraining, synthetic task generation, inference and evaluation.
2. **Prior library:** documented implementations of the investigated prior families.
3. **Experiment registry:** configurations, seeds, architectures, prior parameters, checkpoint identifiers, runtimes and evaluation results.
4. **Checkpoints:** retain the strongest models and representative intermediate checkpoints where reasonable.
5. **Leaderboard:** all completed configurations, clearly distinguishing development results from full repeated-CV results.
6. **Figures:** performance versus training duration, prior comparisons, architecture comparisons, computational cost versus accuracy, and final confusion matrices.
7. **Final report (`REPORT_PFN.md`):** summarize methods, experiments, unsuccessful approaches, promising directions, and the best achieved results.
8. **Reproduction instructions:** exact commands for reproducing the strongest models.

Commit code, configurations, reports and reasonable-sized results to the existing GitHub repository. Store larger checkpoints outside Git and document their locations.

## 13. Success criteria

The primary stretch target is 75% top-1 repeated-CV accuracy on ARTEMIS B3.

Intermediate milestones:

- Establish a functioning nanoTabPFN baseline.
- Demonstrate improvement from specialized pretraining over a comparable generic-prior model.
- Match or exceed the strongest existing repeated-CV baselines.
- Reach 70% accuracy.
- Reach 72–73% accuracy.
- Approach or exceed 75% accuracy if possible.

A successful project does not require reaching 75%. If performance plateaus below the target, report the actual results, investigate plausible reasons, and summarize which methods appear most promising.

The final report should clearly answer:

- What was the strongest custom PFN?
- Which prior produced it?
- How much did specialization improve performance?
- How much pretraining and model capacity were required?
- Did the model outperform ordinary statistical classifiers and full TabPFN?
- What additional improvements appear promising?
- How much confidence should we place in the reported performance, given repeated exploration of a small cohort?

Proceed autonomously within the defined scope and computational budget.
