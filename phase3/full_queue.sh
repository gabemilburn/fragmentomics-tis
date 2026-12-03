#!/bin/bash
# Full repeated-CV (25 saved outer folds) and dev-protocol rows for registered finalists: ./full_queue.sh <name>...
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for n in "$@"; do
  ../.venv/bin/python -m p3.cli full "$n" > "outputs/logs/full_$n.out" 2>&1
  ../.venv/bin/python -m p3.cli full "$n" --dev > "outputs/logs/devens_$n.out" 2>&1
done
