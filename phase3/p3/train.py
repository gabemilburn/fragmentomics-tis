"""Pretraining loop: AdamW, linear warm-up + cosine decay, bf16 autocast, checkpoints at geometric task counts.

A run is fully described by a Run (saved to outputs/runs/<name>.json with costs and the loss curve); checkpoints go to
STORE/runs/<name>/ (outside git).
"""
import dataclasses
import json
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from . import data
from .model import build, load
from .priors import Reference
from .registry import GENERIC, PRIORS
from .tasks import DumpSource, Mixture, SyntheticSource, TaskConfig, make_batch


@dataclass
class Run:
    name: str
    priors: dict                       # prior name -> mixture weight (at start)
    priors_end: dict | None = None     # weights at the end (linear curriculum); None = constant
    prior_overrides: dict = field(default_factory=dict)  # prior name -> PriorConfig field overrides
    model: dict = field(default_factory=lambda: dict(dim=128, heads=4, hidden=256, layers=4, max_classes=10, col_norm=True))
    task: dict = field(default_factory=dict)  # TaskConfig overrides
    tasks: int = 100_000
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup: int = 100
    seed: int = 0
    init: str | None = None            # checkpoint to continue from

    @property
    def dir(self):
        return data.STORE / "runs" / self.name


def sources(run: Run, dev) -> dict:
    ref = Reference(dev) if any(p != GENERIC and PRIORS[p].background != "latent" for p in run.priors) else None
    out = {}
    for p in run.priors:
        if p == GENERIC:
            out[p] = DumpSource(data.STORE / "generic_scm", dev)
        else:
            out[p] = SyntheticSource(dataclasses.replace(PRIORS[p], **run.prior_overrides.get(p, {})), dev, ref)
    return out


def checkpoint_marks(total: int) -> list[int]:
    marks = [m for m in (2 ** i * 5_000 for i in range(20)) if m < total]
    return marks + [total]


def train(run: Run, dev="cuda", mem_frac=0.5) -> dict:
    torch.cuda.set_per_process_memory_fraction(mem_frac)  # leave room for concurrent evaluation jobs
    torch.manual_seed(run.seed)
    run.dir.mkdir(parents=True, exist_ok=True)
    model = build(run.model).to(dev) if run.init is None else load(run.init, dev).train()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=run.weight_decay, betas=(0.9, 0.95))
    steps = run.tasks // run.batch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / run.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    mix = Mixture(sources(run, dev), run.priors, run.priors_end)
    tc = TaskConfig(**run.task)
    g = torch.Generator().manual_seed(run.seed)
    marks, ckpts, curve, losses = checkpoint_marks(run.tasks), [], [], []
    log = open(data.OUT / "logs" / f"{run.name}.log", "a")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(steps):
        batch, _ = make_batch(mix, tc, run.batch, g, step / steps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch.x, batch.y_train, batch.n_classes)
        loss = F.cross_entropy(logits.float().flatten(0, 1), batch.y_test.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        seen = (step + 1) * run.batch
        if (step + 1) % 50 == 0:
            curve.append((seen, float(np.mean(losses)), time.time() - t0))
            print(f"{run.name} tasks {seen} loss {np.mean(losses):.4f} t {time.time() - t0:.0f}s", file=log, flush=True)
            losses = []
        if marks and seen >= marks[0]:
            path = run.dir / f"ckpt_{marks.pop(0):07d}.pt"
            model.save(path, tasks=seen)
            ckpts.append(str(path))
    record = dict(run=dataclasses.asdict(run), params=n_params, train_seconds=time.time() - t0,
                  peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30, tasks_seen=steps * run.batch,
                  checkpoints=ckpts, curve=curve)
    (data.OUT / "runs").mkdir(parents=True, exist_ok=True)
    (data.OUT / "runs" / f"{run.name}.json").write_text(json.dumps(record, indent=1))
    return record
