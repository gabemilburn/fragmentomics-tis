#!/bin/bash
# Train then dev-evaluate each run in order: ./queue.sh <run>...
cd "$(dirname "$0")"
mkdir -p outputs/logs
PY=../.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for r in "$@"; do
  $PY -m p3.cli train "$r" > "outputs/logs/train_$r.out" 2>&1 && \
  $PY -m p3.cli dev "$r" --ckpts all --reps ${REPS:-pca25 pca50 pca100} > "outputs/logs/dev_$r.out" 2>&1
done
