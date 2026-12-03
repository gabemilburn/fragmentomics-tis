"""Fold-local fine-tuning (B3 with supervised information): adapt a pretrained PFN to tasks built from the training
rows of one partition before predicting its held-out rows.

A real task is a random split of the partition's training specimens into labelled context and query rows, on a random
subset of the raw features, passed through the same train-local representation as every other task. Real batches
alternate with batches from a synthetic prior to limit drift. Only the partition's training rows and labels are used,
so inner validations fine-tune on inner-training rows and outer folds on outer-training rows.
"""
import copy

import torch
import torch.nn.functional as F

from . import data
from .evaluate import K, PFNPredictor, parse_rep
from .tasks import Mixture, TaskConfig, finish, make_batch
from .train import Run, sources


class FineTunePredictor:
    def __init__(self, base: PFNPredictor, steps=200, lr=1e-4, batch=16, ctx_frac=0.75, feature_frac=(0.5, 1.0),
                 prior: str | None = "latent", seed=0):
        self.base, self.steps, self.lr, self.batch = base, steps, lr, batch
        self.ctx_frac, self.feature_frac, self.seed = ctx_frac, feature_frac, seed
        self.mix = None
        if prior:
            self.mix = Mixture(sources(Run("ft", {prior: 1.0}), base.dev), {prior: 1.0})
        self.k = int(base.rep.rpartition(":")[2][3:])

    def real_batch(self, x: torch.Tensor, y: torch.Tensor, g: torch.Generator, gd: torch.Generator):
        n, P = x.shape
        frac = torch.empty(1).uniform_(*self.feature_frac, generator=g).item()
        cols = torch.randperm(P, generator=g)[: int(frac * P)].to(x.device)
        rows = torch.stack([torch.randperm(n, generator=g) for _ in range(self.batch)]).to(x.device)
        xb, yb = x[:, cols][rows], y[rows]
        tc = TaskConfig(n_test=n - int(self.ctx_frac * n), pca_k=(self.k,))
        return finish(xb, yb, K, tc, gd)

    def __call__(self, tr, te):
        X, y, _ = data.artemis(parse_rep(self.base.rep)[0])
        dev = self.base.dev
        model = copy.deepcopy(self.base.model).train()
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=0.01, betas=(0.9, 0.95))
        g = torch.Generator().manual_seed(self.seed)
        gd = torch.Generator(device=dev).manual_seed(self.seed)
        x, yt = torch.tensor(X[tr], device=dev), torch.tensor(y[tr], device=dev)
        tc = TaskConfig()
        for step in range(self.steps):
            if self.mix is not None and step % 2:
                batch, _ = make_batch(self.mix, tc, self.batch, g)
            else:
                batch = self.real_batch(x, yt, g, gd)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch.x, batch.y_train, batch.n_classes)
            loss = F.cross_entropy(logits.float().flatten(0, 1), batch.y_test.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        tuned = copy.copy(self.base)
        tuned.model = model.eval()
        return tuned(tr, te)
