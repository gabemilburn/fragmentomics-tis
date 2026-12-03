"""Turn prior draws into model-ready batches: front-load every class into the labelled rows, split, apply the same
train-local representation used on real folds (standardize -> PCA-k), and randomly permute class labels."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .prep import represent
from .priors import Prior, PriorConfig, Reference


@dataclass
class TaskConfig:
    n_train: tuple = (90, 200)
    n_test: int = 64
    classes: tuple = (3, 7)
    p_max_classes: float = 0.6          # P(C = classes[1])
    pca_k: tuple = (16, 25, 32, 50, 64, 100, 125)  # None in the tuple means unreduced
    scale: bool = True  # per-feature standardization before PCA; False for fixed-scale inputs (healthy z, 'hpca')


@dataclass
class Batch:
    x: torch.Tensor        # (B, n_train + n_test, k)
    y_train: torch.Tensor  # (B, n_train)
    y_test: torch.Tensor   # (B, n_test)
    n_classes: int


def front_load(x: torch.Tensor, y: torch.Tensor, per_class: int, g: torch.Generator):
    """Random row order, then move the first `per_class` rows of each class to the front."""
    B, R = y.shape
    perm = torch.rand(B, R, generator=g, device=y.device).argsort(1)
    y = y.gather(1, perm)
    onehot = torch.nn.functional.one_hot(y, int(y.max()) + 1)
    rank = (onehot.cumsum(1) * onehot).sum(-1) - 1
    order = (rank >= per_class).float().argsort(dim=1, stable=True)
    perm = perm.gather(1, order)
    return x.gather(1, perm[..., None].expand_as(x)), y.gather(1, order)


def finish(x, y, C, tc: TaskConfig, g) -> Batch:
    B, R, _ = x.shape
    dev = x.device
    n_train = R - tc.n_test
    x, y = front_load(x, y, 2, g)
    k = tc.pca_k[int(torch.randint(len(tc.pca_k), (1,), generator=g, device=dev))]
    x = represent(x, n_train, k, scale=tc.scale)
    perm = torch.rand(B, C, generator=g, device=dev).argsort(1)
    y = perm.gather(1, y)
    return Batch(x, y[:, :n_train], y[:, n_train:], C)


class SyntheticSource:
    def __init__(self, cfg: PriorConfig, dev="cuda", ref: Reference | None = None):
        self.prior, self.dev = Prior(cfg, dev, ref), dev

    def __call__(self, B, R, C, g):
        return self.prior.sample(B, R, C, g)


class DumpSource:
    """Generic SCM tasks from p3.generic shards, held in pinned CPU memory."""

    def __init__(self, path, dev="cuda"):
        self.shards = [torch.load(p, weights_only=True) for p in sorted(Path(path).glob("shard_*.pt"))]
        self.dev = dev

    def __call__(self, B, R, C, g):
        d = g.device
        s = self.shards[int(torch.randint(len(self.shards), (1,), generator=g, device=d))]
        idx = torch.randint(len(s["x"]), (B,), generator=g, device=d).cpu()
        rows = torch.randperm(s["x"].shape[1], generator=g, device=d)[:R].cpu()
        x = s["x"][idx][:, rows].to(self.dev).float()
        y = s["y"][idx][:, rows].to(self.dev).long()
        return x, y, int(y.max()) + 1


@dataclass
class Mixture:
    """Draw each batch from one source; weights may move linearly from `start` to `end` over training."""
    sources: dict
    start: dict
    end: dict = field(default=None)

    def weights(self, progress: float) -> np.ndarray:
        end = self.end or self.start
        w = np.array([(1 - progress) * self.start[k] + progress * end[k] for k in self.sources])
        return w / w.sum()


def make_batch(mix: Mixture, tc: TaskConfig, B: int, g: torch.Generator, progress: float = 0.0) -> tuple[Batch, str]:
    names = list(mix.sources)
    name = names[int(torch.multinomial(torch.tensor(mix.weights(progress)), 1, generator=g))]
    n_train = int(torch.randint(tc.n_train[0], tc.n_train[1] + 1, (1,), generator=g))
    lo, hi = tc.classes
    C = hi if torch.rand(1, generator=g) < tc.p_max_classes else int(torch.randint(lo, hi, (1,), generator=g))
    out = mix.sources[name](B, n_train + tc.n_test, C, g_dev(g, mix.sources[name]))
    x, y = out[:2]
    C = out[2] if len(out) == 3 else C
    return finish(x, y, C, tc, g_dev(g, mix.sources[name])), name


_dev_gens: dict = {}


def g_dev(g: torch.Generator, source) -> torch.Generator:
    """A device generator seeded from the CPU generator (one per device, reseeded deterministically each call)."""
    dev = source.dev
    gd = _dev_gens.setdefault(str(dev), torch.Generator(device=dev))
    gd.manual_seed(int(torch.randint(2**62, (1,), generator=g)))
    return gd
