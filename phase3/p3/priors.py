"""Synthetic classification priors for high-dimensional fragmentomics-like tasks (batched, on GPU).

A task is raw features x (B, R, P) and labels y (B, R) over C classes. A prior is a composition of
  background  - nuisance variation of the feature vectors (synthetic latent factors, a Gaussian fitted to the
                independent reference pool, or real reference specimens),
  signal      - class mean shifts (dense, sparse, background-subspace or genome-structured), scaled per specimen by a
                tumour-fraction-like amplitude, optionally with a shared "cancer" component and sub-types,
  labels      - class-conditional (labels first, then features) or discriminative (labels from a random function
                of the background).
No prior here touches ARTEMIS TOO specimens or labels; the reference pool is independent (see data.reference).
Train/test splitting and preprocessing are applied afterwards (tasks.py), identically to real folds.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from . import data


def logu(lo: float, hi: float, *shape, g: torch.Generator, dev) -> torch.Tensor:
    return torch.exp(torch.empty(shape, device=dev).uniform_(math.log(lo), math.log(hi), generator=g))


def unif(lo: float, hi: float, *shape, g: torch.Generator, dev) -> torch.Tensor:
    return torch.empty(shape, device=dev).uniform_(lo, hi, generator=g)


def rms_normalize(m: torch.Tensor) -> torch.Tensor:
    return m / m.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)


class Reference:
    """Statistics of the standardized independent reference pool (n ~ 1,480 specimens x 2,322 features)."""

    def __init__(self, dev, n_axes: int = 256, n_cancer_axes: int = 64):
        x, meta = data.reference("B3")
        x = torch.tensor(x, device=dev, dtype=torch.float64)
        x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
        u, s, vt = torch.linalg.svd(x, full_matrices=False)
        self.x = x.float()
        self.axes = vt[:n_axes].T.float().contiguous()  # (P, n_axes)
        self.evals = (s[:n_axes] ** 2 / (len(x) - 1)).float()
        self.resid_sd = (x - (u[:, :n_axes] * s[:n_axes]) @ vt[:n_axes]).std(0).float()
        self.modality = data.modality("B3")
        self.cohort = meta.cohort.to_numpy()
        # cancer deviation subspace: reference cancers (LUCAS lung, liver-risk) minus the healthy mean
        healthy = torch.tensor((meta.type == "healthy").to_numpy(), device=dev)
        dev_c = x[~healthy] - x[healthy].mean(0)
        _, sc, vc = torch.linalg.svd(dev_c, full_matrices=False)
        self.cancer_axes = (vc[:n_cancer_axes].T * (sc[:n_cancer_axes] / sc[0])).float().contiguous()  # (P, q), scaled


@dataclass
class PriorConfig:
    background: str = "latent"            # latent | emp | ref
    signals: tuple = ("dense", "sparse", "subspace")  # mixed per task with Dirichlet weights
    labels: str = "conditional"           # conditional | discriminative
    effect: tuple = (0.1, 1.5)            # per-feature class-shift scale (sd units), log-uniform
    amp_sd: tuple = (0.0, 1.0)            # log-normal sd of the per-specimen signal amplitude
    shared: float = 0.5                   # probability of a shared cancer component
    subtypes: float = 0.3                 # probability of within-class sub-types
    hetero: float = 0.15                  # max log-sd of class-specific background scale
    label_noise: tuple = (0.0, 0.1)
    feature_frac: tuple = (0.3, 1.0)      # random column subset (emp/ref backgrounds)
    latent_p: tuple = (200, 2322)         # raw dimension (latent background)
    task_std: bool = True                 # standardize the background within each task; False keeps the reference
                                          # pool's fixed per-feature scale (pairs with TaskConfig.scale=False / 'hpca')
    extra: dict = field(default_factory=dict)


class Prior:
    def __init__(self, cfg: PriorConfig, dev="cuda", ref: Reference | None = None):
        self.cfg, self.dev = cfg, dev
        self.ref = ref if ref is not None or cfg.background == "latent" else Reference(dev)

    # ---- backgrounds: return x (B, R, P) and a basis (B, P, q) spanning its dominant variation ----
    def bg_latent(self, B, R, g):
        c, dev = self.cfg, self.dev
        P = int(torch.randint(c.latent_p[0], c.latent_p[1] + 1, (1,), generator=g, device=dev))
        r = int(logu(2, 128, 1, g=g, dev=dev))
        spectrum = torch.arange(1, r + 1, device=dev)[None] ** -unif(0.2, 1.5, B, 1, g=g, dev=dev)
        W = torch.randn(B, P, r, generator=g, device=dev) * spectrum[:, None]
        z = torch.randn(B, R, r, generator=g, device=dev)
        noise_sd = logu(0.1, 3, B, 1, 1, g=g, dev=dev) * logu(0.5, 2, B, 1, P, g=g, dev=dev)
        W = W / W.square().sum(-1, keepdim=True).mean(1, keepdim=True).sqrt()
        x = z @ W.transpose(1, 2) + noise_sd * torch.randn(B, R, P, generator=g, device=dev)
        return x, W, None

    def _columns(self, g):
        P = self.ref.x.shape[1]
        n = int(P * unif(*self.cfg.feature_frac, 1, g=g, dev=self.dev))
        return torch.randperm(P, generator=g, device=self.dev)[:n].sort().values

    def bg_emp(self, B, R, g):
        """Gaussian with the reference covariance (top axes + residual), spectrum randomly perturbed per task."""
        ref, dev = self.ref, self.dev
        cols = self._columns(g)
        q = ref.axes.shape[1]
        ev = ref.evals[None] * torch.exp(unif(0.1, 1.0, B, 1, g=g, dev=dev) * torch.randn(B, q, generator=g, device=dev))
        tilt = torch.arange(1, q + 1, device=dev)[None] ** unif(-0.5, 0.5, B, 1, g=g, dev=dev)
        z = torch.randn(B, R, q, generator=g, device=dev) * (ev * tilt).sqrt()[:, None]
        axes = ref.axes[cols]
        x = z @ axes.T + ref.resid_sd[cols] * torch.randn(B, R, len(cols), generator=g, device=dev)
        return x, axes.expand(B, -1, -1), cols

    def bg_ref(self, B, R, g):
        """Real reference specimens, sampled without replacement per task."""
        ref, dev = self.ref, self.dev
        cols = self._columns(g)
        idx = torch.rand(B, len(ref.x), generator=g, device=dev).argsort(1)[:, :R]
        return ref.x[idx][..., cols], ref.axes[cols].expand(B, -1, -1), cols

    # ---- class signals: (B, C, P), unit RMS per class ----
    def signal(self, kind, B, C, P, basis, cols, g):
        dev = self.dev
        if kind == "dense":
            return torch.randn(B, C, P, generator=g, device=dev)
        if kind == "sparse":
            rho = logu(0.003, 0.2, B, 1, 1, g=g, dev=dev)
            return torch.randn(B, C, P, generator=g, device=dev) * (torch.rand(B, C, P, generator=g, device=dev) < rho)
        if kind == "subspace":
            q = basis.shape[-1]
            w = torch.arange(1, q + 1, device=dev)[None, None] ** -unif(0, 1.5, B, 1, 1, g=g, dev=dev)
            return (torch.randn(B, C, q, generator=g, device=dev) * w) @ basis.transpose(1, 2)
        if kind == "genomic":
            return self.genomic(B, C, cols, g)
        if kind == "cancer":  # random combinations of real cancer-vs-healthy deviation axes (singular-value weighted)
            A = self.ref.cancer_axes[cols]
            return torch.randn(B, C, A.shape[1], generator=g, device=dev) @ A.T
        raise ValueError(kind)

    def genomic(self, B, C, cols, g):
        """Simplified tumour-derived signal on the ARTEMIS feature layout: piecewise-constant copy-number segments over
        the ordered 5 Mb bins (coverage; mirrored with random sign/weight in the size ratio), smooth fragment-size
        profiles (ratio), and shifts shared within random blocks of the remaining modalities. Feature order within
        states/histone/repeat is not genomic, so those get block-shared shifts only."""
        dev, mod = self.dev, self.ref.modality
        P = len(mod)
        out = torch.zeros(B, C, P, device=dev)
        nb = int((mod == "cov").sum())
        cov, rat = np.flatnonzero(mod == "cov"), np.flatnonzero(mod == "ratio")
        n_seg = int(logu(4, 60, 1, g=g, dev=dev))
        bounds = torch.rand(B, C, n_seg, generator=g, device=dev).mul(nb).long().sort(-1).values
        seg_id = (torch.arange(nb, device=dev)[None, None, :, None] >= bounds[..., None, :]).sum(-1)  # (B, C, nb)
        seg_val = torch.randn(B, C, n_seg + 1, generator=g, device=dev) * (torch.rand(B, C, n_seg + 1, generator=g, device=dev) < 0.4)
        cna = seg_val.gather(-1, seg_id)
        smooth = torch.cumsum(torch.randn(B, C, nb, generator=g, device=dev), -1)
        smooth = smooth - smooth.mean(-1, keepdim=True)
        mix = unif(-1, 1, B, C, 1, g=g, dev=dev)
        out[..., cov] = cna
        out[..., rat] = mix * cna + rms_normalize(smooth)
        for m in ("zscore", "states", "histone", "repeat"):
            idx = np.flatnonzero(mod == m)
            nblk = max(2, len(idx) // 10)
            blk = torch.randint(nblk, (len(idx),), generator=g, device=dev)
            out[..., idx] = torch.randn(B, C, nblk, generator=g, device=dev)[..., blk] + 0.5 * torch.randn(B, C, len(idx), generator=g, device=dev)
        w = logu(0.2, 5, B, 1, len(data.MODALITIES), g=g, dev=dev)
        for j, m in enumerate(data.MODALITIES):
            out[..., mod == m] *= w[..., j:j + 1]
        return out[..., cols]

    def class_signal(self, B, C, P, basis, cols, g):
        c, dev = self.cfg, self.dev
        kinds = c.signals
        wts = torch.distributions.Dirichlet(torch.full((len(kinds),), 0.7, device=dev)).sample((B,))
        m = sum(wts[:, i, None, None] * rms_normalize(self.signal(k, B, C, P, basis, cols, g)) for i, k in enumerate(kinds))
        if c.shared > 0:
            shared = rms_normalize(self.signal(kinds[0], B, 1, P, basis, cols, g))
            on = (torch.rand(B, 1, 1, generator=g, device=dev) < c.shared) * unif(0, 2, B, 1, 1, g=g, dev=dev)
            m = rms_normalize(m) + on * shared
        return m

    # ---- labels ----
    @staticmethod
    def prevalence_labels(B, R, C, g, dev):
        """Labels with Dirichlet prevalences; the first 2C rows cycle through all classes so every class is in the
        labelled part (rows are later used as labelled context in order, test rows come last)."""
        alpha = logu(2, 30, B, 1, g=g, dev=dev)
        pi = torch.distributions.Dirichlet(alpha.expand(B, C)).sample()
        y = torch.multinomial(pi, R, replacement=True, generator=g)
        y[:, : 2 * C] = torch.arange(C, device=dev).repeat(2)
        return y

    def discriminative_labels(self, x, basis, C, g):
        """y = argmax_c f_c(z) + temperature * Gumbel, z = background projected on its dominant axes; f linear or
        random Fourier features. Class biases are calibrated to Dirichlet target prevalences."""
        B, R, _ = x.shape
        dev = self.dev
        q = int(logu(2, min(64, basis.shape[-1]), 1, g=g, dev=dev))
        z = x @ basis[..., :q]
        z = (z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(1e-6)
        if torch.rand(1, generator=g, device=dev) < 0.5:
            f = z @ torch.randn(B, q, C, generator=g, device=dev) / math.sqrt(q)
        else:
            nf = 128
            om = torch.randn(B, q, nf, generator=g, device=dev) * logu(0.1, 1, B, 1, 1, g=g, dev=dev)
            ph = unif(0, 2 * math.pi, B, 1, nf, g=g, dev=dev)
            f = torch.cos(z @ om + ph) @ torch.randn(B, nf, C, generator=g, device=dev) * math.sqrt(2 / nf)
        f = f / f.std((1, 2), keepdim=True) * logu(1, 16, B, 1, 1, g=g, dev=dev)
        target = torch.distributions.Dirichlet(logu(2, 30, B, 1, g=g, dev=dev).expand(B, C)).sample()
        bias = torch.zeros(B, 1, C, device=dev)
        for _ in range(20):
            freq = torch.softmax((f + bias) * 4, -1).mean(1, keepdim=True)
            bias = bias + 0.5 * (target.log()[:, None] - freq.clamp_min(1e-6).log())
        gumbel = -torch.log(-torch.log(torch.rand(B, R, C, generator=g, device=dev).clamp(1e-9, 1 - 1e-9)))
        y = (f + bias + gumbel * logu(0.05, 1, B, 1, 1, g=g, dev=dev)).argmax(-1)
        return y

    # ---- task ----
    def sample(self, B: int, R: int, C: int, g: torch.Generator):
        c, dev = self.cfg, self.dev
        x, basis, cols = getattr(self, "bg_" + c.background)(B, R, g)
        if c.task_std:
            x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)
        P = x.shape[-1]
        if c.labels == "discriminative":
            y = self.discriminative_labels(x, basis, C, g)
        else:
            y = self.prevalence_labels(B, R, C, g, dev)
            m = self.class_signal(B, C, P, basis, cols, g)
            if torch.rand(1, generator=g, device=dev) < c.subtypes:
                sub = torch.randint(3, (B, R), generator=g, device=dev)
                m_sub = rms_normalize(torch.randn(B, C, 3, P, generator=g, device=dev)) * unif(0.2, 1, B, 1, 1, 1, g=g, dev=dev)
                shift = m.gather(1, y[..., None].expand(-1, -1, P)) + m_sub[torch.arange(B, device=dev)[:, None], y, sub]
            else:
                shift = m.gather(1, y[..., None].expand(-1, -1, P))
            amp_sd = unif(*c.amp_sd, B, 1, 1, g=g, dev=dev)
            amp = torch.exp(amp_sd * torch.randn(B, R, 1, generator=g, device=dev) - amp_sd ** 2 / 2)
            effect = logu(*c.effect, B, 1, 1, g=g, dev=dev)
            scale = torch.exp(unif(0, c.hetero, B, 1, 1, g=g, dev=dev) * torch.randn(B, C, 1, generator=g, device=dev))
            x = x * scale.gather(1, y[..., None]) + effect * amp * shift
        noise = unif(*c.label_noise, B, 1, g=g, dev=dev)
        flip = torch.rand(B, R, generator=g, device=dev) < noise
        flip[:, : 2 * C] = False
        y = torch.where(flip, torch.randint(C, (B, R), generator=g, device=dev), y)
        return x, y
