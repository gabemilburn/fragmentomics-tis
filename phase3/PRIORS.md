# Prior library

Implementation: `p3/priors.py` (components), `p3/registry.py` (named families), `p3/generic.py` (generic SCM baseline),
`p3/tasks.py` (shared task pipeline). All synthetic priors run batched on the GPU (32 tasks of 264 rows x up to 2,322 raw
features in ~12 ms).

## Shared task pipeline (all priors, and the real folds)

1. A prior draws raw features `x` (B tasks x R rows x P features) and labels over C classes.
   C = 7 with probability 0.6, otherwise uniform on 3-6. R = n_train + 64, n_train ~ U{90..200} (real contexts: ~120 inner,
   ~180 outer).
2. Rows are shuffled, then the first two rows of every class are moved to the front so each class is in the labelled part.
3. Train-local representation (`p3/prep.py`), identical to the one applied to ARTEMIS folds: per-feature standardization
   with labelled-row statistics -> PCA fitted on the labelled rows only, k drawn from {16, 25, 32, 50, 64, 100, 125}
   (capped at n_train - 1). Scores are divided by the leading component's SD, so the relative variance of components is kept.
4. Class labels are randomly permuted per task.

Because the model only ever sees PCA scores produced by this pipeline, any raw-feature prior is mapped into the input
distribution the real data will have after the same preprocessing.

## Notation

Background `b_i in R^P` (standardized per feature within the task), class `y_i`, class signal `m_c in R^P` with unit RMS
per feature, effect `g ~ logU(0.1, 1.5)` (per-feature shift in background-SD units), specimen amplitude
`a_i = exp(s z_i - s^2/2)`, `z_i ~ N(0,1)`, `s ~ U(amp_sd)` (tumour-fraction-like heterogeneity; mean 1). Class-conditional
features: `x_i = b_i * exp(h_{y_i}) + g a_i (m_{y_i} + d_{y_i, t_i})`, where `h_c ~ N(0, U(0, 0.15)^2)` gives class-specific
dispersion and `d_{c,t}` are optional sub-type offsets (probability 0.3; 3 sub-types per class, size U(0.2, 1) of the class
signal). Class prevalences ~ Dirichlet(alpha 1), alpha ~ logU(2, 30). Label noise: a fraction U(0, 0.1) of rows relabelled
uniformly (never the front-loaded context rows).

`cancer` signal (prior `canc`): with `D` = reference cancer specimens (LUCAS lung cancers, liver-risk cancers; n = 292)
minus the healthy reference mean (standardized features), `D = U S V^T`, the class signal is `m_c = V_q diag(s_j / s_1) w_c`,
`w_c ~ N(0, I_64)`: random combinations of the 64 leading real cancer-deviation axes, weighted by their singular values. This
uses the independent cohorts' cancer/healthy flag (never ARTEMIS TOO labels); it is meant to make synthetic tumour signals
live where real tumour-derived changes live (copy-number and fragment-size shifts shared across cancer types).

Signal kinds (mixed per task with Dirichlet(0.7) weights, then RMS-normalized; with probability `shared` a common
"cancer" component of weight U(0, 2) is added to every class):
- `dense`: `m_c ~ N(0, I_P)`.
- `sparse`: Gaussian on a random fraction rho ~ logU(0.003, 0.2) of features, zero elsewhere.
- `subspace`: `m_c = A w_c`, `A` the background's dominant axes, `w_cj ~ N(0, j^(-2 gamma))`, gamma ~ U(0, 0.75):
  classes differ along the high-variance directions of the nuisance variation.
- `genomic` (ARTEMIS feature layout): piecewise-constant copy-number-like segments over the 473 ordered 5 Mb coverage bins
  (4-60 breakpoints, 40% of segments altered); the fragment-size ratio gets a random multiple of the same segments plus a
  random-walk (spatially smooth) profile; z-score, chromatin-state, histone and repeat features get shifts shared within
  random blocks of ~10 features plus feature-level noise; each modality is reweighted by logU(0.2, 5).
  The bin -> arm mapping and the genomic order of the other modalities are not modelled.

## Families

| Name | Plan item | Background | Signal / labels | Uses real data |
|---|---|---|---|---|
| `generic` | A2 | nanoTabICL structural causal model (TFM-Playground), 16-200 numerical features, ExtraTrees predictability filter | SCM categorical node | none |
| `latent` | B1 / B3 | `b = W z + e`, z ~ N(0, I_r), r ~ logU(2, 128), loading columns scaled j^-beta (beta ~ U(0.2, 1.5)), feature noise SD logU(0.1, 3) x logU(0.5, 2) per feature, P ~ U{200..2322} | dense + sparse + subspace, class-conditional | none |
| `latent_disc` | B1 | as `latent` | `y = argmax_c f_c(z) + T Gumbel`, f linear or random Fourier features of the top q ~ logU(2, 64) background axes; class biases calibrated to Dirichlet target prevalences; T ~ logU(0.05, 1) | none |
| `emp` | B2 | Gaussian with the reference-pool covariance: top 256 principal axes, eigenvalues perturbed by exp(N(0, U(0.1, 1)^2)) and tilted by j^U(-0.5, 0.5), plus per-feature residual SD; random 30-100% column subset | dense + sparse + subspace + genomic | reference pool, unlabelled |
| `bio` | B4 | real reference specimens (sampled without replacement), random 30-100% column subset | genomic only, shared cancer component with probability 0.8, amplitude SD U(0.5, 1.5) | reference pool, unlabelled |
| `ref_disc` | B5 | real reference specimens | discriminative labels from random (non)linear functions of the specimens' reference principal coordinates | reference pool, unlabelled |
| `ref` | B4/B2 hybrid | real reference specimens | dense + sparse + subspace + genomic | reference pool, unlabelled |
| `canc` | B7 | real reference specimens | `cancer` + sparse; shared tumour component (prob. 0.8) in the `cancer` span; amplitude SD U(0.3, 1.5) | reference pool + its cancer/healthy flag |
| `m_hybrid` (run) | B6 | mixture per batch: latent 0.4, ref 0.2, bio 0.2, canc 0.2 | | as components |
| `c_gen2lat` (run) | B6 | curriculum: weight moves linearly from generic SCM to latent over training | | none |
| `m_lat_gen` (run) | B6 | mixture: latent 0.8, generic SCM 0.2 | | none |

**Reference pool** (`data.reference`): 1,276 specimens from the ARTEMIS repository's other cohorts with the same 2,322
features: Cristiano detection-cohort healthy individuals (215), LUCAS train and test (853), liver-risk cohort (208). None is a TOO
specimen or belongs to a TOO patient (asserted). Their labels are never used. Since no prior uses ARTEMIS TOO observations or
labels, every checkpoint is pretrained once and reused across all evaluation folds (plan section 8).

**Intended properties.** `latent`/`emp` reproduce p >> n with low effective rank (effective rank of a 180-row task:
31-44 vs 47 for ARTEMIS and 110 for the reference pool as a whole). `ref`/`bio`/`ref_disc` keep the exact marginal distributions,
batch structure and feature redundancy of real cfDNA profiles, and so on. The amplitude term mimics the variable tumour fraction:
the same class signal at different strengths, with the low-amplitude specimens near the background. Effect sizes were calibrated
so that a logistic-regression probe on the 50-PC representation reaches a held-out accuracy of ~0.25 to 0.9 across tasks (the
same probe on ARTEMIS gets ~0.65).
