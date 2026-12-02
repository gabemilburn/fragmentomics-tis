"""Generic-prior baseline: tasks from the nanoTabICL SCM prior (TFM-Playground), dumped once to disk in shards.

Each shard is a group of tasks sharing (rows, features, requested classes); features are numerical only and
standardized per column. Requested classes: 7 with probability 0.6, otherwise uniform on 3-6 (the realised number of
distinct labels may be lower; classes with fewer than 2 rows are rejected).
"""
import argparse
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .vendor import nanotabicl_prior as scm

ROWS = 264
SHARD = 64


def shard(args):
    seed, path = args
    if Path(path).exists():
        return
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = int(np.exp(rng.uniform(math.log(16), math.log(200))))
    c = 7 if rng.random() < 0.6 else int(rng.integers(3, 7))
    xs, ys = [], []
    while len(xs) < SHARD:
        cols = scm.rand_dataset_filtered([0] * d, [c], ROWS)
        x = torch.cat([cols[f"x_{i}"].float() for i in range(d)], -1)
        y = cols["y_0"].long().squeeze(-1).unique(return_inverse=True)[1]
        if y.bincount().min() < 2:
            continue
        x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
        xs.append(x.clamp(-20, 20).half())
        ys.append(y.to(torch.int8))
    torch.save({"x": torch.stack(xs), "y": torch.stack(ys), "classes": c}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--out", default="/home/ubuntu/fragmentomics/p3_store/generic_scm")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(10_000 + i, f"{a.out}/shard_{i:05d}.pt") for i in range(a.shards)]
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(shard, jobs)):
            if i % 50 == 0:
                print(f"{i}/{a.shards}", flush=True)


if __name__ == "__main__":
    main()
