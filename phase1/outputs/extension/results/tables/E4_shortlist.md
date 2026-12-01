| model | fset | pca | source_exp | cv_macro_f1 | cv_top1 |
|---|---|---|---|---|---|
| logreg_l2 | B1 |  | B | 0.621 | 0.626 |
| logreg_l2 | B3 |  | A | 0.671 | 0.683 |
| logreg_enet | B3 |  | A | 0.670 | 0.684 |
| tabpfn | B1 |  | B | 0.668 | 0.671 |
| tabpfn | B3 |  | A | 0.651 | 0.666 |
| mlp | B3 |  | A | 0.660 | 0.675 |
| svm_rbf_wide | B1 |  | E1 | 0.573 | 0.588 |
| svm_rbf_wide | B3 |  | E1 | 0.627 | 0.649 |
| klr_auto | B1 |  | E2 | 0.637 | 0.641 |
| krr_rbf | B3 |  | E2 | 0.680 | 0.688 |
| tabpfn | B3 | 125.000 | E3 | 0.689 | 0.693 |
