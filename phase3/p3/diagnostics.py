"""Prior sanity checks: task difficulty (held-out accuracy of a logistic-regression probe on the same representation)
and spectral similarity to the real data (effective rank of the standardized raw features)."""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from .tasks import TaskConfig, make_batch


def probe(batch, n=16) -> list[float]:
    acc = []
    for i in range(min(n, len(batch.x))):
        x = batch.x[i].cpu().numpy()
        ytr, yte = batch.y_train[i].cpu().numpy(), batch.y_test[i].cpu().numpy()
        clf = LogisticRegression(C=0.1, max_iter=500).fit(x[: len(ytr)], ytr)
        acc.append(float(np.mean(clf.predict(x[len(ytr):]) == yte)))
    return acc


def effective_rank(x: torch.Tensor) -> float:
    """exp(entropy) of the normalized eigenvalue spectrum of the feature correlation matrix (one task)."""
    x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
    s = torch.linalg.svdvals(x.double()) ** 2
    p = s / s.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))


def difficulty(mix, n_batches=6, B=16, seed=0) -> pd.DataFrame:
    g = torch.Generator().manual_seed(seed)
    tc = TaskConfig(n_train=(180, 180), n_test=46, classes=(7, 7), pca_k=(50,))
    rows = []
    for _ in range(n_batches):
        batch, name = make_batch(mix, tc, B, g)
        rows += [{"source": name, "probe_acc": a} for a in probe(batch)]
    return pd.DataFrame(rows)
