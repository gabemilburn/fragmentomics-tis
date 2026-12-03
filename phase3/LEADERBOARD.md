# Leaderboard

Development protocol (repeat 0): **inner** = mean accuracy over the 15 inner validations inside the five repeat-0 outer training sets (the selection metric); **outer-0** = repeat-0 outer accuracy (reported, not used for selection). Full = 25 saved outer partitions, mean ± SD over 5 repeats. All numbers are exploratory: the cohort has been analysed repeatedly.

## Development: best checkpoint x representation per pretraining run

| run | prior(s) | params | train min | tasks | rep | inner acc | inner log loss | outer-0 acc |
|---|---|---|---|---|---|---|---|---|
| l_latent | latent | 0.83M | 40.1 | 500,000 | pca125 | 67.5 ± 1.8 | 1.023 | 68.6 |
| s_latent_nocn | latent | 0.83M | 8.4 | 100,000 | pca100 | 66.8 ± 1.2 | 1.032 | 67.3 |
| s_latent | latent | 0.83M | 4.7 | 80,000 | hpca50 | 66.8 ± 1.6 | 1.019 | 65.0 |
| s_latent_se | latent | 0.83M | 6.1 | 100,000 | pca125 | 66.3 ± 1.7 | 1.025 | 68.6 |
| s_ref | ref | 0.83M | 12.4 | 100,000 | pca100 | 65.8 ± 2.2 | 1.057 | 67.7 |
| m_hybrid | latent+ref+bio+canc | 0.83M | 7.9 | 100,000 | pca100 | 65.6 ± 1.8 | 1.100 | 68.1 |
| s_bio | bio | 0.83M | 11.1 | 100,000 | pca100 | 65.4 ± 1.9 | 1.068 | 66.4 |
| s_emp | emp | 0.83M | 4.0 | 100,000 | pca100 | 62.4 ± 1.5 | 1.136 | 67.7 |
| s_latent_disc | latent_disc | 0.83M | 4.2 | 100,000 | pca50 | 59.3 ± 1.6 | 1.324 | 59.7 |
| s_row | latent | 3.50M | 3.2 | 160,000 | pca125 | 57.7 ± 1.4 | 1.241 | 58.0 |
| s_generic | generic | 0.83M | 11.2 | 100,000 | pca25 | 50.6 ± 1.9 | 1.426 | 52.2 |
| s_ref_disc | ref_disc | 0.83M | 9.5 | 80,000 | pca25 | 33.0 ± 1.4 | 1.746 | 35.4 |

## Development: references and ensembles

| name | inner acc | inner log loss | outer-0 acc |
|---|---|---|---|
| bag_lat | 66.5 ± 2.0 | 1.005 | 65.5 |
| ft_lat_s300_lr0.0001 | 66.0 ± 1.9 | 1.046 | 67.3 |
| ft_lat_s300_lr3e-05 | 66.0 ± 1.7 | 1.048 | 67.7 |
| lr_ref | 65.0 ± 1.9 | 1.157 | 67.7 |
| tabpfn_pca50 | 64.4 ± 1.6 | 1.054 | 69.5 |
| tabpfn_pca125 | 62.7 ± 1.6 | 1.087 | 69.0 |
