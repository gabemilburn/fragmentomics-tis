# Leaderboard

Development protocol (repeat 0): **inner** = mean accuracy over the 15 inner validations inside the five repeat-0 outer training sets (the selection metric); **outer-0** = repeat-0 outer accuracy (reported, not used for selection). Full = 25 saved outer partitions, mean ± SD over 5 repeats. All numbers are exploratory: the cohort has been analysed repeatedly.

## Development: best checkpoint x representation per pretraining run

| run | prior(s) | params | train min | tasks | rep | inner acc | inner log loss | outer-0 acc |
|---|---|---|---|---|---|---|---|---|
| w_canc | canc | 0.83M | 7.6 | 10,000 | hpca125 | 69.0 ± 1.5 | 0.994 | 67.3 |
| s_focus | latent | 0.83M | 24.2 | 200,000 | hpca50 | 68.9 ± 1.6 | 1.000 | 67.7 |
| l_latent_s1 | latent | 0.83M | 32.8 | 160,000 | hpca125 | 68.9 ± 1.5 | 0.990 | 68.6 |
| l_focus_mix | latent+canc | 0.83M | 57.0 | 160,000 | hpca125 | 68.8 ± 1.7 | 1.016 | 67.7 |
| w_canc_mix | canc+latent | 0.83M | 7.4 | 60,000 | hpca125 | 68.7 ± 1.7 | 0.988 | 67.3 |
| l_latent | latent | 0.83M | 40.1 | 500,000 | hpca100 | 68.7 ± 1.9 | 0.988 | 68.6 |
| s_canc_s2 | canc | 0.83M | 12.5 | 80,000 | hpca100 | 68.6 ± 1.6 | 1.121 | 67.7 |
| l_canc | canc | 0.83M | 35.1 | 80,000 | hpca100 | 68.6 ± 1.6 | 1.020 | 67.3 |
| s_canc | canc | 0.83M | 8.3 | 80,000 | hpca100 | 68.1 ± 1.7 | 1.005 | 67.7 |
| s_canc_h | canc | 0.83M | 12.2 | 100,000 | hpca50 | 67.7 ± 1.4 | 1.066 | 64.6 |
| s_latent_nocn | latent | 0.83M | 8.4 | 100,000 | pca100 | 66.8 ± 1.2 | 1.032 | 67.3 |
| s_latent | latent | 0.83M | 4.7 | 80,000 | hpca50 | 66.8 ± 1.6 | 1.019 | 65.0 |
| s_latent_se | latent | 0.83M | 6.1 | 100,000 | pca125 | 66.3 ± 1.7 | 1.025 | 68.6 |
| s_ref | ref | 0.83M | 12.4 | 100,000 | pca100 | 65.8 ± 2.2 | 1.057 | 67.7 |
| m_hybrid | latent+ref+bio+canc | 0.83M | 7.9 | 100,000 | pca100 | 65.6 ± 1.8 | 1.100 | 68.1 |
| s_bio | bio | 0.83M | 11.1 | 100,000 | pca100 | 65.4 ± 1.9 | 1.068 | 66.4 |
| m_lat_gen | latent+generic | 0.83M | 12.9 | 80,000 | pca100 | 64.6 ± 1.8 | 1.100 | 66.8 |
| s_canc_s1 | canc | 0.83M | 12.2 | 100,000 | hpca50 | 63.3 ± 1.6 | 1.281 | 62.4 |
| c_gen2lat | generic+latent | 0.83M | 11.7 | 100,000 | pca50 | 63.0 ± 1.6 | 1.171 | 64.2 |
| s_canc_s3 | canc | 0.83M | 11.9 | 100,000 | hpca100 | 62.6 ± 1.9 | 1.275 | 61.9 |
| s_emp | emp | 0.83M | 4.0 | 100,000 | pca100 | 62.4 ± 1.5 | 1.136 | 67.7 |
| s_latent_disc | latent_disc | 0.83M | 4.2 | 100,000 | pca50 | 59.3 ± 1.6 | 1.324 | 59.7 |
| s_row | latent | 3.50M | 3.2 | 160,000 | pca125 | 57.7 ± 1.4 | 1.241 | 58.0 |
| s_generic | generic | 0.83M | 11.2 | 100,000 | pca25 | 50.6 ± 1.9 | 1.426 | 52.2 |
| s_ref_disc | ref_disc | 0.83M | 9.5 | 80,000 | pca25 | 33.0 ± 1.4 | 1.746 | 35.4 |

## Development: references and ensembles

| name | inner acc | inner log loss | outer-0 acc |
|---|---|---|---|
| F_ens5 | 69.5 ± 1.6 | 0.970 | 69.9 |
| F_ens5_lr | 69.3 ± 1.4 | 0.953 | 69.5 |
| F_focus | 69.1 ± 1.4 | 0.999 | 67.7 |
| F_latent_long | 68.1 ± 1.8 | 0.985 | 69.0 |
| R_latent_long_s1 | 67.1 ± 1.6 | 0.995 | 69.0 |
| F_latent | 66.9 ± 1.6 | 1.004 | 67.7 |
| bag_lat | 66.5 ± 2.0 | 1.005 | 65.5 |
| ft_lat_s300_lr0.0001 | 66.0 ± 1.9 | 1.046 | 67.3 |
| ft_lat_s300_lr3e-05 | 66.0 ± 1.7 | 1.048 | 67.7 |
| lr_ref | 65.0 ± 1.9 | 1.157 | 67.7 |
| tabpfn_pca50 | 64.4 ± 1.6 | 1.054 | 69.5 |
| tabpfn_pca125 | 62.7 ± 1.6 | 1.087 | 69.0 |
| tabpfn_B1 | 61.0 ± 1.6 | 1.195 | 64.2 |
| F_generic | 51.7 ± 2.0 | 1.423 | 51.3 |

## Full repeated CV (25 outer folds)

| name | kind | top1 | macro_f1 | top2 | balanced_acc | auroc | log loss | Brier |
|---|---|---|---|---|---|---|---|---|
| F_ens5_lr | PFN+LR: l_latent@500k hpca100 + s_focus@200k hpca50 + w_canc@60k hpca125 + w_canc_mix@60k hpca125 + l_focus_mix@500k hpca100 | 70.5 ± 1.3 | 70.1 ± 1.3 | 84.7 ± 1.3 | 70.6 ± 1.5 | 92.4 ± 0.4 | 0.914 | 0.423 |
| F_ens5 | PFN: l_latent@500k hpca100 + s_focus@200k hpca50 + w_canc@60k hpca125 + w_canc_mix@60k hpca125 + l_focus_mix@500k hpca100 | 69.4 ± 1.3 | 69.2 ± 1.3 | 83.6 ± 1.4 | 69.8 ± 1.5 | 92.0 ± 0.3 | 0.948 | 0.435 |
| F_latent | PFN: s_latent@100k pca100 | 68.8 ± 1.6 | 67.5 ± 1.5 | 83.2 ± 1.0 | 68.1 ± 1.3 | 92.0 ± 0.4 | 0.955 | 0.441 |
| F_latent_long | PFN: l_latent@500k hpca100 | 68.8 ± 1.5 | 68.5 ± 1.4 | 83.2 ± 1.0 | 69.4 ± 1.6 | 92.1 ± 0.5 | 0.951 | 0.442 |
| R_latent_long_s1 | PFN: l_latent_s1@500k hpca100 | 68.7 ± 1.4 | 68.5 ± 1.3 | 82.4 ± 1.1 | 69.1 ± 1.6 | 92.1 ± 0.4 | 0.945 | 0.438 |
| F_focus | PFN: s_focus@200k hpca50 | 68.5 ± 2.1 | 67.9 ± 2.2 | 83.9 ± 1.1 | 68.8 ± 2.2 | 91.6 ± 0.4 | 0.988 | 0.458 |
| tabpfn_B1 | reference: TabPFN-3.5 (Phase I config), B1 unreduced | 64.1 ± 1.1 | 63.6 ± 1.3 | 78.6 ± 0.7 | 63.1 ± 1.3 | 89.3 ± 0.4 | 1.100 | 0.515 |
| F_generic | PFN: s_generic@100k pca25 | 51.9 ± 1.3 | 49.4 ± 1.8 | 73.0 ± 2.1 | 49.3 ± 1.9 | 84.4 ± 1.0 | 1.375 | 0.645 |

Phase I references (same partitions, top-1): L2 logistic regression 68.3, Elastic net 68.4, Gaussian KRR 68.8, MLP 67.5, TabPFN-3.5 unreduced 66.6, TabPFN-3.5 PCA-125 69.3.
