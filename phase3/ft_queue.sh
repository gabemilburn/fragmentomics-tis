#!/bin/bash
# Evaluate registered predictors/ensembles in order on the development protocol: ./ft_queue.sh <name>...
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for n in "$@"; do ../.venv/bin/python -m p3.cli full "$n" --dev > "outputs/logs/devens_$n.out" 2>&1; done
