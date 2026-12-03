"""Train-local, batched preprocessing shared by synthetic tasks and real folds: standardize, then PCA.

Every statistic is computed from the first n_train rows of each task only.
"""
import torch


def standardize(x: torch.Tensor, n_train: int) -> torch.Tensor:
    mu = x[:, :n_train].mean(1, keepdim=True)
    sd = x[:, :n_train].std(1, keepdim=True)
    return (x - mu) / torch.where(sd > 1e-6, sd, torch.ones_like(sd))


def pca(x: torch.Tensor, n_train: int, k: int) -> torch.Tensor:
    """Project centred rows on the top-k principal axes of the training rows (dual/Gram form, exact for P >> n).

    Scores are divided by the root of the leading eigenvalue, so relative component variances are kept
    while the overall scale is fixed.
    """
    x = x - x[:, :n_train].mean(1, keepdim=True)
    xt = x[:, :n_train].double()
    evals, evecs = torch.linalg.eigh(xt @ xt.transpose(1, 2))  # ascending
    k = min(k, n_train - 1)
    evals, evecs = evals.flip(-1)[..., :k].clamp_min(1e-12), evecs.flip(-1)[..., :k]
    axes = xt.transpose(1, 2) @ evecs / evals.sqrt().unsqueeze(1)  # (B, P, k), orthonormal columns
    scores = (x.double() @ axes) / evals[:, :1].sqrt().unsqueeze(1) * (n_train - 1) ** 0.5
    return scores.float()


def represent(x: torch.Tensor, n_train: int, k: int | None, groups: list[torch.Tensor] | None = None,
              group_k: list[int] | None = None, scale: bool = True) -> torch.Tensor:
    """standardize (scale=False: inputs are already on a fixed scale) -> PCA-k (k=None: unreduced); with groups,
    PCA per feature group (modality-wise) and concatenate."""
    x = standardize(x, n_train) if scale else x - x[:, :n_train].mean(1, keepdim=True)
    if groups is not None:
        return torch.cat([pca(x[..., g], n_train, gk) for g, gk in zip(groups, group_k)], -1)
    return x if k is None else pca(x, n_train, k)
