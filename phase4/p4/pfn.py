"""Frozen Phase III nanoTabPFN checkpoints on any table.

Representation: standardize on the training rows, then PCA fitted on the training rows (p3.prep.represent) to
min(pca_k, numerical rank of the training matrix) components. Class probabilities are averaged over label
permutations (all of them when k! <= n_perm). Training sets larger than the checkpoint's pretraining context are
split into deterministic stratified context blocks; each block predicts every test row and the block probabilities
are averaged, so all labelled cases are used.
"""
import itertools
import math
from functools import cache

import numpy as np
import torch
from p3.model import load
from p3.prep import represent

from .config import cfg, path

C = cfg()["models"]["pfn"]


@cache
def network(name: str) -> torch.nn.Module:
    run, tasks = C["checkpoints"][name]
    return load(path("pfn_checkpoints") / f"{run}_ckpt_{tasks:07d}.pt")


@cache
def context_cap(name: str) -> int:
    """Largest labelled context the checkpoint saw in pretraining (its run's task n_train range)."""
    from p3.runs import RUNS
    from p3.tasks import TaskConfig
    return RUNS[C["checkpoints"][name][0]].task.get("n_train", TaskConfig.n_train)[1]


def blocks(y: np.ndarray, cap: int) -> list[np.ndarray]:
    """ceil(n / cap) blocks; rows sorted by class are dealt round-robin, so every block keeps the class mix."""
    b = -(-len(y) // cap)
    block = np.empty(len(y), int)
    block[np.argsort(y, kind="stable")] = np.arange(len(y)) % b
    return [np.flatnonzero(block == j) for j in range(b)]


def permutations(k: int, n: int, seed: int) -> torch.Tensor:
    """Identity first; every permutation when there are at most n, else n - 1 random ones (Phase III)."""
    if math.factorial(k) <= n:
        return torch.tensor(list(itertools.permutations(range(k))))
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.arange(k)] + [torch.randperm(k, generator=g) for _ in range(n - 1)])


def rank(X: np.ndarray) -> int:
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 1e-6, sd, 1.0)
    s = np.linalg.svd(Z, compute_uv=False)
    return int((s > 1e-6 * s[0]).sum())


@torch.no_grad()
def predict(name: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    dev = "cuda"
    q = min(C["pca_k"], rank(Xtr))
    z = represent(torch.tensor(np.vstack([Xtr, Xte]), dtype=torch.float32, device=dev)[None], len(Xtr), q)
    perms = permutations(k, C["n_perm"], C["seed"]).to(dev)
    net, ctx = network(name), blocks(ytr, context_cap(name))
    probs = []
    for idx in ctx:
        x = torch.cat([z[:, idx], z[:, len(Xtr):]], 1).expand(len(perms), -1, -1)
        y = perms[:, torch.tensor(ytr[idx], device=dev)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x, y, k)
        p = torch.softmax(logits.float(), -1).gather(2, perms[:, None, :].expand(-1, len(Xte), -1))
        probs.append(p.mean(0))
    return torch.stack(probs).mean(0).cpu().numpy(), {"pca_k": q, "context_blocks": len(ctx),
                                                      "context_sizes": [len(i) for i in ctx], "n_perm": len(perms)}
